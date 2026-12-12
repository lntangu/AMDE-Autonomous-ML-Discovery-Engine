//! AMDE 7.0 Rust-Native AlgIR Register VM, AVX2/FMA SIMD Kernels,
//! Fused Optimization Task Rollout Engine, and Behavioral Probe.
//!
//! Strictly CUDA-free (`f64` IEEE-754 parity with Python/NumPy/C99).

use rayon::prelude::*;
use rayon::ThreadPoolBuilder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

static RAYON_POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
pub const MAX_RAYON_WORKERS: usize = 64;

/// Reuse bounded Rayon thread pools across batch calls to avoid per-call thread spawn overhead.
pub fn get_or_create_rayon_pool(workers: usize) -> Result<Arc<rayon::ThreadPool>, AlgIRError> {
    if workers > MAX_RAYON_WORKERS {
        return Err(AlgIRError::InvalidBytecode(format!(
            "worker count {workers} exceeds {MAX_RAYON_WORKERS}"
        )));
    }
    let n = workers.max(1);
    let lock = RAYON_POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    {
        let guard = lock
            .lock()
            .map_err(|_| AlgIRError::InvalidBytecode("Rayon pool lock poisoned".into()))?;
        if let Some(pool) = guard.get(&n) {
            return Ok(Arc::clone(pool));
        }
    }
    let pool = Arc::new(
        ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .map_err(|e| AlgIRError::InvalidBytecode(format!("Rayon pool init failed: {e}")))?,
    );
    let mut guard = lock
        .lock()
        .map_err(|_| AlgIRError::InvalidBytecode("Rayon pool lock poisoned".into()))?;
    let entry = guard.entry(n).or_insert_with(|| Arc::clone(&pool));
    Ok(Arc::clone(entry))
}

pub const ALG_EPS: f64 = 1e-8;
pub const MAX_ABS_VALUE: f64 = 1e12;
pub const MAX_ALGIR_CONST: f64 = 1e4;
pub const MAX_IR_NODES_PER_EXPR: usize = 32;
pub const MAX_IR_TOTAL_NODES: usize = 72;
pub const MAX_IR_DEPTH: usize = 9;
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
/// Bound the per-task rollout/history length before allocation or iteration.
pub const MAX_NATIVE_TASK_STEPS: usize = 1_000_000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NativeTaskError {
    InvalidShape(String),
    DimensionMismatch(String),
    BufferLengthMismatch(String),
    SizeOverflow(String),
    UnsupportedLayout(String),
    InternalInvariant(String),
}

impl std::fmt::Display for NativeTaskError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NativeTaskError::InvalidShape(s) => write!(f, "InvalidShape: {s}"),
            NativeTaskError::DimensionMismatch(s) => write!(f, "DimensionMismatch: {s}"),
            NativeTaskError::BufferLengthMismatch(s) => write!(f, "BufferLengthMismatch: {s}"),
            NativeTaskError::SizeOverflow(s) => write!(f, "SizeOverflow: {s}"),
            NativeTaskError::UnsupportedLayout(s) => write!(f, "UnsupportedLayout: {s}"),
            NativeTaskError::InternalInvariant(s) => write!(f, "InternalInvariant: {s}"),
        }
    }
}

impl std::error::Error for NativeTaskError {}

#[inline]
fn checked_mul_usize(a: usize, b: usize, ctx: &str) -> Result<usize, NativeTaskError> {
    a.checked_mul(b)
        .ok_or_else(|| NativeTaskError::SizeOverflow(format!("{ctx}: {a} * {b} overflows usize")))
}

#[inline]
fn checked_add_usize(a: usize, b: usize, ctx: &str) -> Result<usize, NativeTaskError> {
    a.checked_add(b)
        .ok_or_else(|| NativeTaskError::SizeOverflow(format!("{ctx}: {a} + {b} overflows usize")))
}

#[inline]
fn checked_byte_len<T>(elems: usize, ctx: &str) -> Result<usize, NativeTaskError> {
    let bytes = elems.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| {
        NativeTaskError::SizeOverflow(format!(
            "{ctx}: element count {elems} byte size overflows usize"
        ))
    })?;
    if bytes > isize::MAX as usize {
        return Err(NativeTaskError::SizeOverflow(format!(
            "{ctx}: byte size {bytes} exceeds allocation limit"
        )));
    }
    Ok(bytes)
}

#[inline]
fn require_exact_len(
    actual: usize,
    expected: usize,
    field: &str,
    task_id: &str,
) -> Result<(), NativeTaskError> {
    if actual != expected {
        return Err(NativeTaskError::BufferLengthMismatch(format!(
            "task {task_id:?} field `{field}` expected length {expected}, got {actual}"
        )));
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AlgIRError {
    InvalidBytecode(String),
    Divergence(String),
    Task(NativeTaskError),
}

impl std::fmt::Display for AlgIRError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AlgIRError::InvalidBytecode(s) => write!(f, "InvalidBytecode: {s}"),
            AlgIRError::Divergence(s) => write!(f, "CandidateDivergence: {s}"),
            AlgIRError::Task(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for AlgIRError {}

impl From<NativeTaskError> for AlgIRError {
    fn from(value: NativeTaskError) -> Self {
        AlgIRError::Task(value)
    }
}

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

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IrNodeSpec {
    pub op: String,
    #[serde(rename = "type")]
    pub ir_type: String,
    #[serde(default)]
    pub args: Vec<IrNodeSpec>,
    #[serde(default)]
    pub value: Option<f64>,
    #[serde(default)]
    pub name: Option<String>,
}

impl IrNodeSpec {
    pub fn node_count(&self) -> usize {
        1 + self.args.iter().map(IrNodeSpec::node_count).sum::<usize>()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IrProgramSpec {
    #[serde(default)]
    pub name: String,
    pub m_expr: IrNodeSpec,
    pub v_expr: IrNodeSpec,
    pub delta_expr: IrNodeSpec,
}

impl IrProgramSpec {
    pub fn total_nodes(&self) -> usize {
        self.m_expr.node_count() + self.v_expr.node_count() + self.delta_expr.node_count()
    }
}

fn op_str_to_code(op: &str) -> Result<u8, AlgIRError> {
    match op {
        "const" => Ok(1),
        "neg" => Ok(2),
        "abs" => Ok(3),
        "sign" => Ok(4),
        "sqrt_abs" => Ok(5),
        "rsqrt_safe" => Ok(6),
        "square" => Ok(7),
        "tanh" => Ok(8),
        "softsign" => Ok(9),
        "log1p_abs" => Ok(10),
        "clip_unit" => Ok(11),
        "exp_neg" => Ok(12),
        "rms_norm" => Ok(13),
        "mean_abs" => Ok(14),
        "max_abs" => Ok(15),
        "mean_dot" => Ok(16),
        "add" => Ok(17),
        "sub" => Ok(18),
        "mul" => Ok(19),
        "div_pos" => Ok(20),
        "max" => Ok(21),
        "min" => Ok(22),
        "clip_sym" => Ok(23),
        "lerp" => Ok(24),
        other => Err(AlgIRError::InvalidBytecode(format!(
            "Unsupported op: {other}"
        ))),
    }
}

fn var_name_to_reg(name: &str) -> Result<(usize, bool), AlgIRError> {
    match name {
        "g" => Ok((REG_G, true)),
        "x" => Ok((REG_X, true)),
        "m" => Ok((REG_M, true)),
        "v" => Ok((REG_V, true)),
        "prev_g" => Ok((REG_PREV_G, true)),
        "prev_x" => Ok((REG_PREV_X, true)),
        "t" => Ok((REG_T, false)),
        "lr" => Ok((REG_LR, false)),
        "gn" => Ok((REG_GN, false)),
        "xn" => Ok((REG_XN, false)),
        other => Err(AlgIRError::InvalidBytecode(format!("Unknown var: {other}"))),
    }
}

fn validate_ir_node(
    node: &IrNodeSpec,
    depth: usize,
    nodes_seen: &mut usize,
) -> Result<bool, AlgIRError> {
    if depth > MAX_IR_DEPTH {
        return Err(AlgIRError::InvalidBytecode(format!(
            "IR expression depth {depth} exceeds {MAX_IR_DEPTH}"
        )));
    }
    *nodes_seen = nodes_seen
        .checked_add(1)
        .ok_or_else(|| AlgIRError::InvalidBytecode("IR expression node count overflow".into()))?;
    if *nodes_seen > MAX_IR_NODES_PER_EXPR {
        return Err(AlgIRError::InvalidBytecode(format!(
            "IR expression node count {} exceeds {MAX_IR_NODES_PER_EXPR}",
            *nodes_seen
        )));
    }

    if node.op == "const" {
        if !node.args.is_empty() || node.ir_type != "scalar" {
            return Err(AlgIRError::InvalidBytecode(
                "const requires type=scalar and no args".into(),
            ));
        }
        let value = node
            .value
            .ok_or_else(|| AlgIRError::InvalidBytecode("const requires a numeric value".into()))?;
        if !value.is_finite() || value.abs() > MAX_ALGIR_CONST {
            return Err(AlgIRError::InvalidBytecode(format!(
                "const value {value} must be finite and within +/-{MAX_ALGIR_CONST}"
            )));
        }
        return Ok(false);
    }

    if node.op == "var" {
        if !node.args.is_empty() {
            return Err(AlgIRError::InvalidBytecode("var requires no args".into()));
        }
        let name = node.name.as_deref().unwrap_or("");
        let (_, is_vec) = var_name_to_reg(name)?;
        let expected_type = if is_vec { "vec" } else { "scalar" };
        if node.ir_type != expected_type {
            return Err(AlgIRError::InvalidBytecode(format!(
                "var {name:?} requires type={expected_type}, got {}",
                node.ir_type
            )));
        }
        return Ok(is_vec);
    }

    let op_code = op_str_to_code(&node.op)?;
    let expected_arity = match op_code {
        2..=15 => 1,
        16..=23 => 2,
        24 => 3,
        _ => {
            return Err(AlgIRError::InvalidBytecode(format!(
                "Unsupported operator code {op_code}"
            )))
        }
    };
    if node.args.len() != expected_arity {
        return Err(AlgIRError::InvalidBytecode(format!(
            "op {} requires {expected_arity} args, got {}",
            node.op,
            node.args.len()
        )));
    }

    let mut arg_types = Vec::with_capacity(node.args.len());
    for arg in &node.args {
        arg_types.push(validate_ir_node(arg, depth + 1, nodes_seen)?);
    }
    let expected_is_vec = match op_code {
        2..=12 => arg_types[0],
        13..=16 => {
            if arg_types.iter().any(|&is_vec| !is_vec) {
                return Err(AlgIRError::InvalidBytecode(format!(
                    "reduction op {} requires vector args",
                    node.op
                )));
            }
            false
        }
        17..=23 => arg_types.iter().any(|&is_vec| is_vec),
        24 => {
            if arg_types[2] {
                return Err(AlgIRError::InvalidBytecode(
                    "lerp requires a scalar third argument".into(),
                ));
            }
            arg_types[0] || arg_types[1]
        }
        _ => unreachable!("operator code checked above"),
    };
    let expected_type = if expected_is_vec { "vec" } else { "scalar" };
    if node.ir_type != expected_type {
        return Err(AlgIRError::InvalidBytecode(format!(
            "op {} requires type={expected_type}, got {}",
            node.op, node.ir_type
        )));
    }
    Ok(expected_is_vec)
}

fn compile_ir_node(
    node: &IrNodeSpec,
    next_reg: &mut usize,
    out: &mut Vec<AlgInstr>,
) -> Result<(usize, bool), AlgIRError> {
    if node.op == "var" {
        let name = node.name.as_deref().unwrap_or("");
        return var_name_to_reg(name);
    }
    if node.op == "const" {
        let reg = *next_reg;
        *next_reg += 1;
        if *next_reg > MAX_TOTAL_REGS {
            return Err(AlgIRError::InvalidBytecode(format!(
                "n_regs exceeded {MAX_TOTAL_REGS}"
            )));
        }
        out.push(AlgInstr {
            op: 1,
            out_is_vec: false,
            a_is_vec: false,
            b_is_vec: false,
            out_reg: reg,
            a_reg: 0,
            b_reg: 0,
            c_reg: 0,
            imm: node.value.unwrap_or(0.0),
        });
        return Ok((reg, false));
    }

    let op_code = op_str_to_code(&node.op)?;
    let mut arg_refs: Vec<(usize, bool)> = Vec::with_capacity(node.args.len());
    for arg in &node.args {
        arg_refs.push(compile_ir_node(arg, next_reg, out)?);
    }
    if arg_refs.is_empty() {
        return Err(AlgIRError::InvalidBytecode(format!(
            "Op {} missing args",
            node.op
        )));
    }
    let reg = *next_reg;
    *next_reg += 1;
    if *next_reg > MAX_TOTAL_REGS {
        return Err(AlgIRError::InvalidBytecode(format!(
            "n_regs exceeded {MAX_TOTAL_REGS}"
        )));
    }
    let out_is_vec = node.ir_type == "vec";
    let (a_reg, a_is_vec) = arg_refs[0];
    let (b_reg, b_is_vec) = if arg_refs.len() >= 2 {
        arg_refs[1]
    } else {
        (0, false)
    };
    let c_reg = if arg_refs.len() >= 3 {
        arg_refs[2].0
    } else {
        0
    };
    out.push(AlgInstr {
        op: op_code,
        out_is_vec,
        a_is_vec,
        b_is_vec,
        out_reg: reg,
        a_reg,
        b_reg,
        c_reg,
        imm: 0.0,
    });
    Ok((reg, out_is_vec))
}

impl CompiledProgram {
    pub fn from_ir_program(spec: &IrProgramSpec) -> Result<Self, AlgIRError> {
        let mut m_nodes = 0;
        let mut v_nodes = 0;
        let mut d_nodes = 0;
        validate_ir_node(&spec.m_expr, 1, &mut m_nodes)?;
        validate_ir_node(&spec.v_expr, 1, &mut v_nodes)?;
        validate_ir_node(&spec.delta_expr, 1, &mut d_nodes)?;
        let total_nodes = m_nodes
            .checked_add(v_nodes)
            .and_then(|count| count.checked_add(d_nodes))
            .ok_or_else(|| AlgIRError::InvalidBytecode("IR total node count overflow".into()))?;
        if total_nodes > MAX_IR_TOTAL_NODES {
            return Err(AlgIRError::InvalidBytecode(format!(
                "IR total node count {total_nodes} exceeds {MAX_IR_TOTAL_NODES}"
            )));
        }

        let mut instrs = Vec::with_capacity(32);
        let mut next_reg = NUM_FIXED_REGS;
        let (m_reg, m_is_vec) = compile_ir_node(&spec.m_expr, &mut next_reg, &mut instrs)?;
        let n_m = instrs.len();
        let (v_reg, v_is_vec) = compile_ir_node(&spec.v_expr, &mut next_reg, &mut instrs)?;
        let n_v = instrs.len() - n_m;
        let (d_reg, d_is_vec) = compile_ir_node(&spec.delta_expr, &mut next_reg, &mut instrs)?;
        let n_d = instrs.len() - n_m - n_v;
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
            n_regs: next_reg,
        })
    }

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
        let expected_total = n_m
            .checked_add(n_v)
            .and_then(|s| s.checked_add(n_d))
            .ok_or_else(|| {
                AlgIRError::Task(NativeTaskError::SizeOverflow(format!(
                    "instruction counts {n_m}+{n_v}+{n_d} overflow usize"
                )))
            })?;
        if expected_total != total {
            return Err(AlgIRError::InvalidBytecode(format!(
                "instruction counts {n_m}+{n_v}+{n_d} != {total}"
            )));
        }
        if total > MAX_IR_TOTAL_NODES {
            return Err(AlgIRError::InvalidBytecode(format!(
                "instruction count {total} exceeds {MAX_IR_TOTAL_NODES}"
            )));
        }
        if n_regs != NUM_FIXED_REGS + total {
            return Err(AlgIRError::InvalidBytecode(format!(
                "n_regs={n_regs} does not match fixed registers plus {total} instructions"
            )));
        }
        if !(NUM_FIXED_REGS..=MAX_TOTAL_REGS).contains(&n_regs) {
            return Err(AlgIRError::InvalidBytecode(format!(
                "n_regs={n_regs} out of range [{NUM_FIXED_REGS}, {MAX_TOTAL_REGS}]"
            )));
        }

        let mut instrs = Vec::with_capacity(total);
        let mut reg_is_vec = vec![false; n_regs];
        for reg in [REG_G, REG_X, REG_M, REG_V, REG_PREV_G, REG_PREV_X] {
            reg_is_vec[reg] = true;
        }
        for chunk in code_bytes.chunks_exact(INSTR_BYTES) {
            let op = chunk[0];
            if chunk[1..4].iter().any(|flag| *flag > 1) {
                return Err(AlgIRError::InvalidBytecode(
                    "type flags must be encoded as 0 or 1".into(),
                ));
            }
            if chunk[20..24].iter().any(|byte| *byte != 0) {
                return Err(AlgIRError::InvalidBytecode(
                    "reserved instruction bytes must be zero".into(),
                ));
            }
            let out_is_vec = chunk[1] == 1;
            let a_is_vec = chunk[2] == 1;
            let b_is_vec = chunk[3] == 1;
            let out_reg_i = i32::from_le_bytes(chunk[4..8].try_into().unwrap());
            let a_reg_i = i32::from_le_bytes(chunk[8..12].try_into().unwrap());
            let b_reg_i = i32::from_le_bytes(chunk[12..16].try_into().unwrap());
            let c_reg_i = i32::from_le_bytes(chunk[16..20].try_into().unwrap());
            let imm = f64::from_le_bytes(chunk[24..32].try_into().unwrap());

            let (needs_a, needs_b, needs_c) = match op {
                1 => (false, false, false),
                2..=15 => (true, false, false),
                16..=23 => (true, true, false),
                24 => (true, true, true),
                _ => {
                    return Err(AlgIRError::InvalidBytecode(format!(
                        "unsupported bytecode operator {op}"
                    )))
                }
            };
            let current_reg = NUM_FIXED_REGS + instrs.len();
            if out_reg_i < 0 || out_reg_i as usize != current_reg || current_reg >= n_regs {
                return Err(AlgIRError::InvalidBytecode(format!(
                    "out_reg={out_reg_i} must be the next register {current_reg}"
                )));
            }
            let read_reg = |raw: i32, required: bool, label: &str| {
                if !required {
                    return Ok(0usize);
                }
                if raw < 0 {
                    return Err(AlgIRError::InvalidBytecode(format!(
                        "required {label} register is negative ({raw})"
                    )));
                }
                let reg = raw as usize;
                if reg >= current_reg {
                    return Err(AlgIRError::InvalidBytecode(format!(
                        "{label} register {reg} is not initialized before output register {current_reg}"
                    )));
                }
                Ok(reg)
            };
            let a_reg = read_reg(a_reg_i, needs_a, "a")?;
            let b_reg = read_reg(b_reg_i, needs_b, "b")?;
            let c_reg = read_reg(c_reg_i, needs_c, "c")?;

            if needs_a && reg_is_vec[a_reg] != a_is_vec {
                return Err(AlgIRError::InvalidBytecode(
                    "a register type flag does not match its definition".into(),
                ));
            }
            if needs_b && reg_is_vec[b_reg] != b_is_vec {
                return Err(AlgIRError::InvalidBytecode(
                    "b register type flag does not match its definition".into(),
                ));
            }
            if needs_c && reg_is_vec[c_reg] {
                return Err(AlgIRError::InvalidBytecode(
                    "lerp weight register must be scalar".into(),
                ));
            }
            let expected_out_is_vec = match op {
                1 => {
                    if a_is_vec || b_is_vec {
                        return Err(AlgIRError::InvalidBytecode(
                            "constant instruction cannot have vector argument flags".into(),
                        ));
                    }
                    if !imm.is_finite() || imm.abs() > MAX_ALGIR_CONST {
                        return Err(AlgIRError::InvalidBytecode(
                            "constant immediate must be finite and within AlgIR bounds".into(),
                        ));
                    }
                    false
                }
                2..=12 => {
                    if b_is_vec {
                        return Err(AlgIRError::InvalidBytecode(
                            "unary instruction cannot have a b vector flag".into(),
                        ));
                    }
                    a_is_vec
                }
                13..=15 => {
                    if !a_is_vec || b_is_vec {
                        return Err(AlgIRError::InvalidBytecode(
                            "reduction requires one vector input".into(),
                        ));
                    }
                    false
                }
                16 => {
                    if !a_is_vec || !b_is_vec {
                        return Err(AlgIRError::InvalidBytecode(
                            "mean_dot requires two vector inputs".into(),
                        ));
                    }
                    false
                }
                17..=23 => a_is_vec || b_is_vec,
                24 => a_is_vec || b_is_vec,
                _ => unreachable!("operator code checked above"),
            };
            if out_is_vec != expected_out_is_vec {
                return Err(AlgIRError::InvalidBytecode(
                    "output type flag does not match operator argument types".into(),
                ));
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
            reg_is_vec[current_reg] = out_is_vec;
        }
        for (label, reg, is_vec) in [
            ("m", m_reg, m_is_vec),
            ("v", v_reg, v_is_vec),
            ("delta", d_reg, d_is_vec),
        ] {
            if reg >= n_regs {
                return Err(AlgIRError::InvalidBytecode(format!(
                    "{label} output register {reg} out of range"
                )));
            }
            if reg_is_vec[reg] != is_vec {
                return Err(AlgIRError::InvalidBytecode(format!(
                    "{label} output type flag does not match register {reg}"
                )));
            }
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
        Err(AlgIRError::Divergence(
            "non-finite or overflowing value".into(),
        ))
    }
}

#[inline(always)]
fn check_slice(xs: &[f64]) -> Result<(), AlgIRError> {
    for &v in xs {
        if !v.is_finite() || v.abs() > MAX_ABS_VALUE {
            return Err(AlgIRError::Divergence(
                "non-finite or overflowing vector element".into(),
            ));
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
    pub fn try_new(dim: usize, n_regs: usize) -> Result<Self, NativeTaskError> {
        let n_scratch = n_regs.saturating_sub(NUM_FIXED_REGS);
        let needed = checked_mul_usize(n_scratch, dim, "VmWorkspace::try_new")?;
        checked_byte_len::<f64>(needed, "VmWorkspace::try_new")?;
        Ok(Self {
            scalars: [0.0; MAX_TOTAL_REGS],
            scratch: vec![0.0; needed],
            dim,
        })
    }

    pub fn try_ensure(&mut self, dim: usize, n_regs: usize) -> Result<(), NativeTaskError> {
        let needed = checked_mul_usize(
            n_regs.saturating_sub(NUM_FIXED_REGS),
            dim,
            "VmWorkspace::try_ensure",
        )?;
        checked_byte_len::<f64>(needed, "VmWorkspace::try_ensure")?;
        self.dim = dim;
        if self.scratch.len() < needed {
            self.scratch.resize(needed, 0.0);
        }
        Ok(())
    }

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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SimdIsa {
    Scalar,
    Sse42,
    Avx2Fma,
    Avx512f,
    Neon,
}

impl SimdIsa {
    pub fn as_str(&self) -> &'static str {
        match self {
            SimdIsa::Scalar => "scalar",
            SimdIsa::Sse42 => "sse4.2",
            SimdIsa::Avx2Fma => "avx2+fma",
            SimdIsa::Avx512f => "avx512f",
            SimdIsa::Neon => "neon",
        }
    }
}

#[inline]
pub fn is_simd_isa_supported(isa: SimdIsa) -> bool {
    match isa {
        SimdIsa::Scalar => true,
        SimdIsa::Sse42 => {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                std::arch::is_x86_feature_detected!("sse4.2")
            }
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            {
                false
            }
        }
        SimdIsa::Avx2Fma => {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
            }
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            {
                false
            }
        }
        SimdIsa::Avx512f => {
            #[cfg(target_arch = "x86_64")]
            {
                std::arch::is_x86_feature_detected!("avx512f")
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                false
            }
        }
        SimdIsa::Neon => {
            #[cfg(target_arch = "aarch64")]
            {
                std::arch::is_aarch64_feature_detected!("neon")
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                false
            }
        }
    }
}

#[inline]
pub fn active_simd_isa() -> SimdIsa {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return SimdIsa::Avx512f;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return SimdIsa::Avx2Fma;
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            return SimdIsa::Sse42;
        }
        SimdIsa::Scalar
    }
    #[cfg(target_arch = "x86")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return SimdIsa::Avx2Fma;
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            return SimdIsa::Sse42;
        }
        SimdIsa::Scalar
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return SimdIsa::Neon;
        }
        SimdIsa::Scalar
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    {
        SimdIsa::Scalar
    }
}

#[inline]
pub fn cpu_simd_available() -> bool {
    is_simd_isa_supported(SimdIsa::Avx2Fma)
        || is_simd_isa_supported(SimdIsa::Avx512f)
        || is_simd_isa_supported(SimdIsa::Sse42)
        || is_simd_isa_supported(SimdIsa::Neon)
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

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn adam_f32_chunk(
        x_init: &[f32],
        g_in: &[f32],
        steps: usize,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        out: &mut [f32],
    ) {
        let n = out.len();
        let mut i = 0usize;
        let vb1 = _mm256_set1_ps(beta1);
        let v1mb1 = _mm256_set1_ps(1.0 - beta1);
        let vb2 = _mm256_set1_ps(beta2);
        let v1mb2 = _mm256_set1_ps(1.0 - beta2);
        let vlr = _mm256_set1_ps(lr);
        let veps = _mm256_set1_ps(eps);
        let vreg = _mm256_set1_ps(0.01);
        let vlo = _mm256_set1_ps(-10.0);
        let vhi = _mm256_set1_ps(10.0);
        let vsign = _mm256_set1_ps(-0.0);
        while i + 8 <= n {
            let mut vx = _mm256_loadu_ps(x_init.as_ptr().add(i));
            let vg = _mm256_loadu_ps(g_in.as_ptr().add(i));
            let mut vm = _mm256_setzero_ps();
            let mut vv = _mm256_setzero_ps();
            for _ in 0..steps {
                let grad = _mm256_fmadd_ps(vreg, vx, vg);
                vm = _mm256_fmadd_ps(vb1, vm, _mm256_mul_ps(v1mb1, grad));
                vv = _mm256_fmadd_ps(vb2, vv, _mm256_mul_ps(v1mb2, _mm256_mul_ps(grad, grad)));
                let vabs = _mm256_andnot_ps(vsign, vv);
                let denom = _mm256_add_ps(_mm256_sqrt_ps(_mm256_add_ps(vabs, veps)), veps);
                let delta = _mm256_div_ps(vm, denom);
                let dclamp = _mm256_min_ps(vhi, _mm256_max_ps(vlo, delta));
                vx = _mm256_fnmadd_ps(vlr, dclamp, vx);
            }
            _mm256_storeu_ps(out.as_mut_ptr().add(i), vx);
            i += 8;
        }
        let one_m_b1 = 1.0f32 - beta1;
        let one_m_b2 = 1.0f32 - beta2;
        while i < n {
            let mut x = *x_init.get_unchecked(i);
            let g = *g_in.get_unchecked(i);
            let mut m = 0.0f32;
            let mut v = 0.0f32;
            for _ in 0..steps {
                let grad = g + 0.01f32 * x;
                m = beta1 * m + one_m_b1 * grad;
                v = beta2 * v + one_m_b2 * (grad * grad);
                let d = m / ((v.abs() + eps).sqrt() + eps);
                x -= lr * d.clamp(-10.0, 10.0);
            }
            *out.get_unchecked_mut(i) = x;
            i += 1;
        }
    }
}

// Runtime-checked x86/x86_64 SSE4.2 fallback SIMD kernels (2-wide f64) for pre-AVX2 CPUs.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod sse42_kernels {
    use super::MAX_ABS_VALUE;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    #[target_feature(enable = "sse4.2")]
    pub unsafe fn sum_sq(u: &[f64]) -> f64 {
        let n = u.len();
        let mut i = 0usize;
        let mut acc = _mm_setzero_pd();
        while i + 2 <= n {
            let v = _mm_loadu_pd(u.as_ptr().add(i));
            acc = _mm_add_pd(acc, _mm_mul_pd(v, v));
            i += 2;
        }
        let mut tmp = [0.0f64; 2];
        _mm_storeu_pd(tmp.as_mut_ptr(), acc);
        let mut s = tmp[0] + tmp[1];
        while i < n {
            let v = *u.get_unchecked(i);
            s += v * v;
            i += 1;
        }
        s
    }

    #[target_feature(enable = "sse4.2")]
    pub unsafe fn sum_dot(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len().min(b.len());
        let mut i = 0usize;
        let mut acc = _mm_setzero_pd();
        while i + 2 <= n {
            let va = _mm_loadu_pd(a.as_ptr().add(i));
            let vb = _mm_loadu_pd(b.as_ptr().add(i));
            acc = _mm_add_pd(acc, _mm_mul_pd(va, vb));
            i += 2;
        }
        let mut tmp = [0.0f64; 2];
        _mm_storeu_pd(tmp.as_mut_ptr(), acc);
        let mut s = tmp[0] + tmp[1];
        while i < n {
            s += *a.get_unchecked(i) * *b.get_unchecked(i);
            i += 1;
        }
        s
    }

    #[target_feature(enable = "sse4.2")]
    pub unsafe fn bin_vv(op: u8, a: &[f64], b: &[f64], out: &mut [f64], eps: f64) -> bool {
        let n = out.len();
        let mut i = 0usize;
        let sign_mask = _mm_set1_pd(-0.0f64);
        let eps_v = _mm_set1_pd(eps);
        let max_v = _mm_set1_pd(MAX_ABS_VALUE);
        let neg_max_v = _mm_set1_pd(-MAX_ABS_VALUE);
        while i + 2 <= n {
            let va = _mm_loadu_pd(a.as_ptr().add(i));
            let vb = _mm_loadu_pd(b.as_ptr().add(i));
            let res = match op {
                17 => _mm_add_pd(va, vb),
                18 => _mm_sub_pd(va, vb),
                19 => _mm_mul_pd(va, vb),
                20 => {
                    let abs_b = _mm_andnot_pd(sign_mask, vb);
                    _mm_div_pd(va, _mm_add_pd(abs_b, eps_v))
                }
                21 => _mm_max_pd(va, vb),
                22 => _mm_min_pd(va, vb),
                _ => {
                    let abs_b = _mm_andnot_pd(sign_mask, vb);
                    let bound = _mm_add_pd(abs_b, eps_v);
                    let neg_bound = _mm_sub_pd(_mm_setzero_pd(), bound);
                    _mm_min_pd(bound, _mm_max_pd(neg_bound, va))
                }
            };
            let ok_hi = _mm_cmple_pd(res, max_v);
            let ok_lo = _mm_cmpge_pd(res, neg_max_v);
            if _mm_movemask_pd(_mm_and_pd(ok_hi, ok_lo)) != 0b11 {
                return false;
            }
            _mm_storeu_pd(out.as_mut_ptr().add(i), res);
            i += 2;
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

    #[target_feature(enable = "sse4.2")]
    pub unsafe fn update_x(x: &[f64], d: &[f64], lr: f64, out_x: &mut [f64]) -> bool {
        let n = out_x.len();
        let mut i = 0usize;
        let v_lr = _mm_set1_pd(lr);
        let max_v = _mm_set1_pd(MAX_ABS_VALUE);
        let neg_max_v = _mm_set1_pd(-MAX_ABS_VALUE);
        while i + 2 <= n {
            let vx = _mm_loadu_pd(x.as_ptr().add(i));
            let vd = _mm_loadu_pd(d.as_ptr().add(i));
            let nx = _mm_sub_pd(vx, _mm_mul_pd(vd, v_lr));
            let ok_hi = _mm_cmple_pd(nx, max_v);
            let ok_lo = _mm_cmpge_pd(nx, neg_max_v);
            if _mm_movemask_pd(_mm_and_pd(ok_hi, ok_lo)) != 0b11 {
                return false;
            }
            _mm_storeu_pd(out_x.as_mut_ptr().add(i), nx);
            i += 2;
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

// Runtime-guarded AVX-512F kernels (8-wide f64) compiled strictly under runtime CPU detection.
#[cfg(target_arch = "x86_64")]
mod avx512_kernels {
    use super::MAX_ABS_VALUE;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512f")]
    pub unsafe fn sum_sq(u: &[f64]) -> f64 {
        let n = u.len();
        let mut i = 0usize;
        let mut acc = _mm512_setzero_pd();
        while i + 8 <= n {
            let v = _mm512_loadu_pd(u.as_ptr().add(i));
            acc = _mm512_fmadd_pd(v, v, acc);
            i += 8;
        }
        let mut tmp = [0.0f64; 8];
        _mm512_storeu_pd(tmp.as_mut_ptr(), acc);
        let mut s = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
        while i < n {
            let v = *u.get_unchecked(i);
            s += v * v;
            i += 1;
        }
        s
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn sum_dot(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len().min(b.len());
        let mut i = 0usize;
        let mut acc = _mm512_setzero_pd();
        while i + 8 <= n {
            let va = _mm512_loadu_pd(a.as_ptr().add(i));
            let vb = _mm512_loadu_pd(b.as_ptr().add(i));
            acc = _mm512_fmadd_pd(va, vb, acc);
            i += 8;
        }
        let mut tmp = [0.0f64; 8];
        _mm512_storeu_pd(tmp.as_mut_ptr(), acc);
        let mut s = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
        while i < n {
            s += *a.get_unchecked(i) * *b.get_unchecked(i);
            i += 1;
        }
        s
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn bin_vv(op: u8, a: &[f64], b: &[f64], out: &mut [f64], eps: f64) -> bool {
        let n = out.len();
        let mut i = 0usize;
        let eps_v = _mm512_set1_pd(eps);
        let max_v = _mm512_set1_pd(MAX_ABS_VALUE);
        let neg_max_v = _mm512_set1_pd(-MAX_ABS_VALUE);
        while i + 8 <= n {
            let va = _mm512_loadu_pd(a.as_ptr().add(i));
            let vb = _mm512_loadu_pd(b.as_ptr().add(i));
            let res = match op {
                17 => _mm512_add_pd(va, vb),
                18 => _mm512_sub_pd(va, vb),
                19 => _mm512_mul_pd(va, vb),
                20 => {
                    let abs_b = _mm512_abs_pd(vb);
                    _mm512_div_pd(va, _mm512_add_pd(abs_b, eps_v))
                }
                21 => _mm512_max_pd(va, vb),
                22 => _mm512_min_pd(va, vb),
                _ => {
                    let abs_b = _mm512_abs_pd(vb);
                    let bound = _mm512_add_pd(abs_b, eps_v);
                    let neg_bound = _mm512_sub_pd(_mm512_setzero_pd(), bound);
                    _mm512_min_pd(bound, _mm512_max_pd(neg_bound, va))
                }
            };
            let ok_hi = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(res, max_v);
            let ok_lo = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(res, neg_max_v);
            if (ok_hi & ok_lo) != 0xFF {
                return false;
            }
            _mm512_storeu_pd(out.as_mut_ptr().add(i), res);
            i += 8;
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

    #[target_feature(enable = "avx512f")]
    pub unsafe fn update_x(x: &[f64], d: &[f64], lr: f64, out_x: &mut [f64]) -> bool {
        let n = out_x.len();
        let mut i = 0usize;
        let neg_lr = _mm512_set1_pd(-lr);
        let max_v = _mm512_set1_pd(MAX_ABS_VALUE);
        let neg_max_v = _mm512_set1_pd(-MAX_ABS_VALUE);
        while i + 8 <= n {
            let vx = _mm512_loadu_pd(x.as_ptr().add(i));
            let vd = _mm512_loadu_pd(d.as_ptr().add(i));
            let nx = _mm512_fmadd_pd(vd, neg_lr, vx);
            let ok_hi = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(nx, max_v);
            let ok_lo = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(nx, neg_max_v);
            if (ok_hi & ok_lo) != 0xFF {
                return false;
            }
            _mm512_storeu_pd(out_x.as_mut_ptr().add(i), nx);
            i += 8;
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

// Runtime-detected ARM AArch64 NEON SIMD kernels (2-wide f64).
#[cfg(target_arch = "aarch64")]
mod neon_kernels {
    use super::MAX_ABS_VALUE;
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub unsafe fn sum_sq(u: &[f64]) -> f64 {
        let n = u.len();
        let mut i = 0usize;
        let mut acc = vdupq_n_f64(0.0);
        while i + 2 <= n {
            let v = vld1q_f64(u.as_ptr().add(i));
            acc = vfmaq_f64(acc, v, v);
            i += 2;
        }
        let mut s = vgetq_lane_f64::<0>(acc) + vgetq_lane_f64::<1>(acc);
        while i < n {
            let v = *u.get_unchecked(i);
            s += v * v;
            i += 1;
        }
        s
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn sum_dot(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len().min(b.len());
        let mut i = 0usize;
        let mut acc = vdupq_n_f64(0.0);
        while i + 2 <= n {
            let va = vld1q_f64(a.as_ptr().add(i));
            let vb = vld1q_f64(b.as_ptr().add(i));
            acc = vfmaq_f64(acc, va, vb);
            i += 2;
        }
        let mut s = vgetq_lane_f64::<0>(acc) + vgetq_lane_f64::<1>(acc);
        while i < n {
            s += *a.get_unchecked(i) * *b.get_unchecked(i);
            i += 1;
        }
        s
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn bin_vv(op: u8, a: &[f64], b: &[f64], out: &mut [f64], eps: f64) -> bool {
        let n = out.len();
        let mut i = 0usize;
        let eps_v = vdupq_n_f64(eps);
        let max_v = vdupq_n_f64(MAX_ABS_VALUE);
        let neg_max_v = vdupq_n_f64(-MAX_ABS_VALUE);
        while i + 2 <= n {
            let va = vld1q_f64(a.as_ptr().add(i));
            let vb = vld1q_f64(b.as_ptr().add(i));
            let res = match op {
                17 => vaddq_f64(va, vb),
                18 => vsubq_f64(va, vb),
                19 => vmulq_f64(va, vb),
                20 => {
                    let abs_b = vabsq_f64(vb);
                    vdivq_f64(va, vaddq_f64(abs_b, eps_v))
                }
                21 => vmaxq_f64(va, vb),
                22 => vminq_f64(va, vb),
                _ => {
                    let abs_b = vabsq_f64(vb);
                    let bound = vaddq_f64(abs_b, eps_v);
                    let neg_bound = vnegq_f64(bound);
                    vminq_f64(bound, vmaxq_f64(neg_bound, va))
                }
            };
            let ok_hi = vcleq_f64(res, max_v);
            let ok_lo = vcgeq_f64(res, neg_max_v);
            let ok = vandq_u64(ok_hi, ok_lo);
            if vgetq_lane_u64::<0>(ok) == 0 || vgetq_lane_u64::<1>(ok) == 0 {
                return false;
            }
            vst1q_f64(out.as_mut_ptr().add(i), res);
            i += 2;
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

    #[target_feature(enable = "neon")]
    pub unsafe fn update_x(x: &[f64], d: &[f64], lr: f64, out_x: &mut [f64]) -> bool {
        let n = out_x.len();
        let mut i = 0usize;
        let v_lr = vdupq_n_f64(lr);
        let max_v = vdupq_n_f64(MAX_ABS_VALUE);
        let neg_max_v = vdupq_n_f64(-MAX_ABS_VALUE);
        while i + 2 <= n {
            let vx = vld1q_f64(x.as_ptr().add(i));
            let vd = vld1q_f64(d.as_ptr().add(i));
            let nx = vfmsq_f64(vx, vd, v_lr);
            let ok_hi = vcleq_f64(nx, max_v);
            let ok_lo = vcgeq_f64(nx, neg_max_v);
            let ok = vandq_u64(ok_hi, ok_lo);
            if vgetq_lane_u64::<0>(ok) == 0 || vgetq_lane_u64::<1>(ok) == 0 {
                return false;
            }
            vst1q_f64(out_x.as_mut_ptr().add(i), nx);
            i += 2;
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

/// Execute f32 Adam rollout over a contiguous slice using cached Rayon workers + AVX2/FMA SIMD.
pub fn run_adam_partition_f32(
    x_init: &[f32],
    g_in: &[f32],
    steps: usize,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    out: &mut [f32],
    threads: usize,
) -> Result<(), AlgIRError> {
    let n = out.len();
    if x_init.len() != n || g_in.len() != n {
        return Err(AlgIRError::InvalidBytecode(
            "mismatched f32 partition lengths".into(),
        ));
    }
    if n == 0 {
        return Ok(());
    }
    let use_avx2 = is_simd_isa_supported(SimdIsa::Avx2Fma);
    let run_chunk = |xi: &[f32], gi: &[f32], oi: &mut [f32]| {
        if use_avx2 && oi.len() >= 16 {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            unsafe {
                avx2_kernels::adam_f32_chunk(xi, gi, steps, lr, beta1, beta2, eps, oi);
                return;
            }
        }
        let one_m_b1 = 1.0f32 - beta1;
        let one_m_b2 = 1.0f32 - beta2;
        for idx in 0..oi.len() {
            let mut x = xi[idx];
            let g = gi[idx];
            let mut m = 0.0f32;
            let mut v = 0.0f32;
            for _ in 0..steps {
                let grad = g + 0.01f32 * x;
                m = beta1 * m + one_m_b1 * grad;
                v = beta2 * v + one_m_b2 * (grad * grad);
                let d = m / ((v.abs() + eps).sqrt() + eps);
                x -= lr * d.clamp(-10.0, 10.0);
            }
            oi[idx] = x;
        }
    };

    let n_threads = threads.max(1);
    if n_threads <= 1 || n < 4096 {
        run_chunk(x_init, g_in, out);
        return Ok(());
    }
    let pool = get_or_create_rayon_pool(n_threads)?;
    let chunk_size = ((n / n_threads).max(1024) + 7) & !7;
    pool.install(|| {
        out.par_chunks_mut(chunk_size)
            .enumerate()
            .for_each(|(cidx, ochunk)| {
                let start = cidx * chunk_size;
                let end = start + ochunk.len();
                run_chunk(&x_init[start..end], &g_in[start..end], ochunk);
            });
    });
    Ok(())
}

#[inline]
fn dispatch_sum_sq(u: &[f64], isa: SimdIsa) -> f64 {
    match isa {
        #[cfg(target_arch = "x86_64")]
        SimdIsa::Avx512f => unsafe { avx512_kernels::sum_sq(u) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SimdIsa::Avx2Fma => unsafe { avx2_kernels::sum_sq(u) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SimdIsa::Sse42 => unsafe { sse42_kernels::sum_sq(u) },
        #[cfg(target_arch = "aarch64")]
        SimdIsa::Neon => unsafe { neon_kernels::sum_sq(u) },
        _ => u.iter().map(|v| v * v).sum::<f64>(),
    }
}

#[inline]
fn dispatch_sum_dot(a: &[f64], b: &[f64], isa: SimdIsa) -> f64 {
    match isa {
        #[cfg(target_arch = "x86_64")]
        SimdIsa::Avx512f => unsafe { avx512_kernels::sum_dot(a, b) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SimdIsa::Avx2Fma => unsafe { avx2_kernels::sum_dot(a, b) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SimdIsa::Sse42 => unsafe { sse42_kernels::sum_dot(a, b) },
        #[cfg(target_arch = "aarch64")]
        SimdIsa::Neon => unsafe { neon_kernels::sum_dot(a, b) },
        _ => a.iter().zip(b.iter()).map(|(x, y)| x * y).sum::<f64>(),
    }
}

#[inline]
fn dispatch_bin_vv(op: u8, a: &[f64], b: &[f64], out: &mut [f64], isa: SimdIsa) -> bool {
    match isa {
        #[cfg(target_arch = "x86_64")]
        SimdIsa::Avx512f => unsafe { avx512_kernels::bin_vv(op, a, b, out, ALG_EPS) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SimdIsa::Avx2Fma => unsafe { avx2_kernels::bin_vv(op, a, b, out, ALG_EPS) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SimdIsa::Sse42 => unsafe { sse42_kernels::bin_vv(op, a, b, out, ALG_EPS) },
        #[cfg(target_arch = "aarch64")]
        SimdIsa::Neon => unsafe { neon_kernels::bin_vv(op, a, b, out, ALG_EPS) },
        _ => false,
    }
}

#[inline]
fn dispatch_update_x(x: &[f64], d: &[f64], lr: f64, out_x: &mut [f64], isa: SimdIsa) -> bool {
    match isa {
        #[cfg(target_arch = "x86_64")]
        SimdIsa::Avx512f => unsafe { avx512_kernels::update_x(x, d, lr, out_x) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SimdIsa::Avx2Fma => unsafe { avx2_kernels::update_x(x, d, lr, out_x) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SimdIsa::Sse42 => unsafe { sse42_kernels::update_x(x, d, lr, out_x) },
        #[cfg(target_arch = "aarch64")]
        SimdIsa::Neon => unsafe { neon_kernels::update_x(x, d, lr, out_x) },
        _ => {
            for i in 0..out_x.len() {
                let nx = x[i] - lr * d[i];
                if !nx.is_finite() || nx.abs() > MAX_ABS_VALUE {
                    return false;
                }
                out_x[i] = nx;
            }
            true
        }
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
    isa: SimdIsa,
) -> Result<(), AlgIRError> {
    let simd = isa != SimdIsa::Scalar && dim >= 8;
    for ins in instrs {
        if ins.op == 1 {
            scalars[ins.out_reg] = check_val(ins.imm)?;
            continue;
        }
        match ins.op {
            13 => {
                // rms_norm
                let u = read_vec_reg(ins.a_reg, dim, g, x, m, v, pg, px, scratch);
                let acc: f64 = if simd {
                    dispatch_sum_sq(u, isa)
                } else {
                    u.iter().map(|v| v * v).sum::<f64>()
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
                let acc: f64 = if simd {
                    dispatch_sum_dot(a, b, isa)
                } else {
                    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum::<f64>()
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
                            eval_unary_vec(
                                ins.op,
                                &right[..dim],
                                &mut left[out_off..out_off + dim],
                            )?;
                        } else {
                            return Err(AlgIRError::InvalidBytecode(
                                "aliasing unary output".into(),
                            ));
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
                    if simd
                        && ins.a_is_vec
                        && ins.b_is_vec
                        && ins.a_reg != ins.out_reg
                        && ins.b_reg != ins.out_reg
                    {
                        // Fast path: vector-vector binary op with SIMD when neither input aliases output.
                        let (a_ptr, b_ptr, out_ptr) = {
                            let a_sl = read_vec_reg(ins.a_reg, dim, g, x, m, v, pg, px, scratch);
                            let b_sl = read_vec_reg(ins.b_reg, dim, g, x, m, v, pg, px, scratch);
                            (
                                a_sl.as_ptr(),
                                b_sl.as_ptr(),
                                scratch[out_off..out_off + dim].as_mut_ptr(),
                            )
                        };
                        let ok = unsafe {
                            let a_sl = std::slice::from_raw_parts(a_ptr, dim);
                            let b_sl = std::slice::from_raw_parts(b_ptr, dim);
                            let out_sl = std::slice::from_raw_parts_mut(out_ptr, dim);
                            dispatch_bin_vv(ins.op, a_sl, b_sl, out_sl, isa)
                        };
                        if !ok {
                            return Err(AlgIRError::Divergence(
                                "overflow or non-finite in bin_vv".into(),
                            ));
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
            other => {
                return Err(AlgIRError::InvalidBytecode(format!(
                    "unsupported opcode {other}"
                )))
            }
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
                *o = if uv > 0.0 {
                    1.0
                } else if uv < 0.0 {
                    -1.0
                } else {
                    0.0
                };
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

#[allow(clippy::too_many_arguments)]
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
    let isa = if use_simd && x.len() >= 8 {
        active_simd_isa()
    } else {
        SimdIsa::Scalar
    };
    step_vm_into_isa(
        prog,
        ws,
        g,
        x,
        m,
        v,
        pg,
        px,
        t_val,
        lr,
        out_x,
        out_m,
        out_v,
        out_d,
        Some(isa),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn step_vm_into_isa(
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
    forced_isa: Option<SimdIsa>,
) -> Result<(), AlgIRError> {
    let dim = x.len();
    if dim == 0
        || g.len() != dim
        || m.len() != dim
        || v.len() != dim
        || pg.len() != dim
        || px.len() != dim
        || out_x.len() != dim
        || out_m.len() != dim
        || out_v.len() != dim
        || out_d.len() != dim
    {
        return Err(AlgIRError::InvalidBytecode(
            "mismatched vector lengths".into(),
        ));
    }
    check_slice(g)?;
    check_slice(x)?;
    ws.try_ensure(dim, prog.n_regs).map_err(AlgIRError::Task)?;

    let requested = forced_isa.unwrap_or_else(active_simd_isa);
    let isa = if is_simd_isa_supported(requested) {
        requested
    } else {
        return Err(AlgIRError::InvalidBytecode(format!(
            "Requested SIMD ISA {:?} is unsupported on this CPU",
            requested
        )));
    };
    let simd = isa != SimdIsa::Scalar && dim >= 8;
    let eff_isa = if simd { isa } else { SimdIsa::Scalar };
    let (sum_gg, sum_xx): (f64, f64) = if simd {
        (dispatch_sum_sq(g, eff_isa), dispatch_sum_sq(x, eff_isa))
    } else {
        (
            g.iter().map(|z| z * z).sum::<f64>(),
            x.iter().map(|z| z * z).sum::<f64>(),
        )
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
        eff_isa,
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
        eff_isa,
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
        eff_isa,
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
        if !dispatch_update_x(x, out_d, lr, out_x, eff_isa) {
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

    pub fn checked_dim(&self) -> Result<usize, NativeTaskError> {
        let tid = self.task_id();
        match self {
            NativeTaskSpec::Quadratic { dim, .. }
            | NativeTaskSpec::Rosenbrock { dim, .. }
            | NativeTaskSpec::Rastrigin { dim, .. }
            | NativeTaskSpec::AnisoQuartic { dim, .. }
            | NativeTaskSpec::SaddleChain { dim, .. }
            | NativeTaskSpec::ShiftedGriewank { dim, .. }
            | NativeTaskSpec::HuberSparse { dim, .. } => {
                if *dim == 0 {
                    return Err(NativeTaskError::InvalidShape(format!(
                        "task {tid:?} requires dim > 0, got 0"
                    )));
                }
                Ok(*dim)
            }
            NativeTaskSpec::BinaryLogReg { dim_w, .. } => {
                if *dim_w == 0 {
                    return Err(NativeTaskError::InvalidShape(format!(
                        "task {tid:?} requires dim_w > 0, got 0"
                    )));
                }
                checked_add_usize(*dim_w, 1, "BinaryLogReg dim_w + 1")
            }
            NativeTaskSpec::Softmax4Class { dim_in, n_cls, .. } => {
                if *dim_in == 0 || *n_cls == 0 {
                    return Err(NativeTaskError::InvalidShape(format!(
                        "task {tid:?} requires dim_in > 0 and n_cls > 0, got dim_in={dim_in}, n_cls={n_cls}"
                    )));
                }
                let w_len = checked_mul_usize(*dim_in, *n_cls, "Softmax4Class dim_in * n_cls")?;
                checked_add_usize(w_len, *n_cls, "Softmax4Class dim_in * n_cls + n_cls")
            }
            NativeTaskSpec::MatrixFactorization { m_rows, rank, .. } => {
                if *m_rows == 0 || *rank == 0 {
                    return Err(NativeTaskError::InvalidShape(format!(
                        "task {tid:?} requires m_rows > 0 and rank > 0, got m_rows={m_rows}, rank={rank}"
                    )));
                }
                let half = checked_mul_usize(*m_rows, *rank, "MatrixFactorization m_rows * rank")?;
                checked_mul_usize(2, half, "MatrixFactorization 2 * m_rows * rank")
            }
            NativeTaskSpec::SklearnMlp2Layer {
                d_in,
                hidden,
                n_out,
                ..
            } => {
                if *d_in == 0 || *hidden == 0 || *n_out == 0 {
                    return Err(NativeTaskError::InvalidShape(format!(
                        "task {tid:?} requires d_in > 0, hidden > 0, and n_out > 0, got d_in={d_in}, hidden={hidden}, n_out={n_out}"
                    )));
                }
                let l1 = checked_mul_usize(*d_in, *hidden, "SklearnMlp2Layer d_in * hidden")?;
                let l1b = checked_add_usize(l1, *hidden, "SklearnMlp2Layer d_in*hidden + hidden")?;
                let l2 = checked_mul_usize(*hidden, *n_out, "SklearnMlp2Layer hidden * n_out")?;
                let l2b = checked_add_usize(l1b, l2, "SklearnMlp2Layer + hidden*n_out")?;
                checked_add_usize(l2b, *n_out, "SklearnMlp2Layer + n_out")
            }
        }
    }

    pub fn validate(&self) -> Result<usize, NativeTaskError> {
        let tid = self.task_id();
        let steps = self.steps();
        if steps == 0 {
            return Err(NativeTaskError::InvalidShape(format!(
                "task {tid:?} must request at least one optimization step"
            )));
        }
        if steps > MAX_NATIVE_TASK_STEPS {
            return Err(NativeTaskError::InvalidShape(format!(
                "task {tid:?} steps {steps} exceeds the maximum of {MAX_NATIVE_TASK_STEPS}"
            )));
        }
        checked_add_usize(steps, 1, "task steps + history slot")?;
        let dim = self.checked_dim()?;
        checked_byte_len::<f64>(dim, "task dim")?;

        match self {
            NativeTaskSpec::Quadratic {
                dim: d,
                steps,
                init_x,
                hess_row_major,
                x_star,
                drift_rate,
                noise_flat,
                ..
            } => {
                if !drift_rate.is_finite() {
                    return Err(NativeTaskError::InvalidShape(format!(
                        "task {tid:?} drift_rate must be finite"
                    )));
                }
                let hess_len = checked_mul_usize(*d, *d, "Quadratic hess_row_major")?;
                checked_byte_len::<f64>(hess_len, "Quadratic hess_row_major")?;
                require_exact_len(init_x.len(), *d, "init_x", tid)?;
                require_exact_len(hess_row_major.len(), hess_len, "hess_row_major", tid)?;
                require_exact_len(x_star.len(), *d, "x_star", tid)?;
                if !noise_flat.is_empty() {
                    let s_p1 = checked_add_usize(*steps, 1, "Quadratic steps + 1")?;
                    let expected_noise = checked_mul_usize(s_p1, *d, "Quadratic noise_flat")?;
                    checked_byte_len::<f64>(expected_noise, "Quadratic noise_flat")?;
                    require_exact_len(noise_flat.len(), expected_noise, "noise_flat", tid)?;
                }
            }
            NativeTaskSpec::Rosenbrock { dim: d, init_x, .. }
            | NativeTaskSpec::SaddleChain { dim: d, init_x, .. } => {
                require_exact_len(init_x.len(), *d, "init_x", tid)?;
            }
            NativeTaskSpec::Rastrigin {
                dim: d,
                init_x,
                shift,
                ..
            } => {
                require_exact_len(init_x.len(), *d, "init_x", tid)?;
                require_exact_len(shift.len(), *d, "shift", tid)?;
            }
            NativeTaskSpec::AnisoQuartic {
                dim: d,
                init_x,
                scales,
                x_star,
                ..
            } => {
                require_exact_len(init_x.len(), *d, "init_x", tid)?;
                require_exact_len(scales.len(), *d, "scales", tid)?;
                require_exact_len(x_star.len(), *d, "x_star", tid)?;
            }
            NativeTaskSpec::ShiftedGriewank {
                dim: d,
                init_x,
                shift,
                inv_sqrt,
                ..
            } => {
                require_exact_len(init_x.len(), *d, "init_x", tid)?;
                require_exact_len(shift.len(), *d, "shift", tid)?;
                require_exact_len(inv_sqrt.len(), *d, "inv_sqrt", tid)?;
            }
            NativeTaskSpec::BinaryLogReg {
                n_samples,
                dim_w,
                init_x,
                x_mat,
                y_vec,
                ..
            } => {
                if *n_samples == 0 {
                    return Err(NativeTaskError::InvalidShape(format!(
                        "task {tid:?} requires n_samples > 0"
                    )));
                }
                let x_len = checked_mul_usize(*n_samples, *dim_w, "BinaryLogReg x_mat")?;
                checked_byte_len::<f64>(x_len, "BinaryLogReg x_mat")?;
                checked_byte_len::<f64>(*n_samples, "BinaryLogReg y_vec")?;
                require_exact_len(init_x.len(), dim, "init_x", tid)?;
                require_exact_len(x_mat.len(), x_len, "x_mat", tid)?;
                require_exact_len(y_vec.len(), *n_samples, "y_vec", tid)?;
            }
            NativeTaskSpec::HuberSparse {
                n_samples,
                dim: d,
                init_x,
                x_mat,
                y_vec,
                delta,
                ..
            } => {
                if *n_samples == 0 {
                    return Err(NativeTaskError::InvalidShape(format!(
                        "task {tid:?} requires n_samples > 0"
                    )));
                }
                if !delta.is_finite() || *delta <= 0.0 {
                    return Err(NativeTaskError::InvalidShape(format!(
                        "task {tid:?} requires finite delta > 0, got {delta}"
                    )));
                }
                let x_len = checked_mul_usize(*n_samples, *d, "HuberSparse x_mat")?;
                checked_byte_len::<f64>(x_len, "HuberSparse x_mat")?;
                checked_byte_len::<f64>(*n_samples, "HuberSparse y_vec")?;
                require_exact_len(init_x.len(), *d, "init_x", tid)?;
                require_exact_len(x_mat.len(), x_len, "x_mat", tid)?;
                require_exact_len(y_vec.len(), *n_samples, "y_vec", tid)?;
            }
            NativeTaskSpec::Softmax4Class {
                n_samples,
                dim_in,
                n_cls,
                init_x,
                x_mat,
                y_idx,
                ..
            } => {
                if *n_samples == 0 {
                    return Err(NativeTaskError::InvalidShape(format!(
                        "task {tid:?} requires n_samples > 0"
                    )));
                }
                if *n_cls > 16 {
                    return Err(NativeTaskError::UnsupportedLayout(format!(
                        "task {tid:?} n_cls={n_cls} exceeds fixed stack capacity 16"
                    )));
                }
                let x_len = checked_mul_usize(*n_samples, *dim_in, "Softmax4Class x_mat")?;
                checked_byte_len::<f64>(x_len, "Softmax4Class x_mat")?;
                checked_byte_len::<usize>(*n_samples, "Softmax4Class y_idx")?;
                require_exact_len(init_x.len(), dim, "init_x", tid)?;
                require_exact_len(x_mat.len(), x_len, "x_mat", tid)?;
                require_exact_len(y_idx.len(), *n_samples, "y_idx", tid)?;
                for (row_i, &yi) in y_idx.iter().enumerate() {
                    if yi >= *n_cls {
                        return Err(NativeTaskError::DimensionMismatch(format!(
                            "task {tid:?} y_idx[{row_i}]={yi} out of range 0..{n_cls}"
                        )));
                    }
                }
            }
            NativeTaskSpec::MatrixFactorization {
                m_rows,
                init_x,
                m_target,
                ..
            } => {
                let target_len =
                    checked_mul_usize(*m_rows, *m_rows, "MatrixFactorization m_target")?;
                checked_byte_len::<f64>(target_len, "MatrixFactorization m_target")?;
                require_exact_len(init_x.len(), dim, "init_x", tid)?;
                require_exact_len(m_target.len(), target_len, "m_target", tid)?;
            }
            NativeTaskSpec::SklearnMlp2Layer {
                d_in,
                n_out,
                is_reg,
                batch_size,
                n_train,
                n_test,
                steps,
                init_x,
                x_train,
                y_train_reg,
                y_train_cls,
                x_test,
                y_test_reg,
                y_test_cls,
                batch_indices,
                ..
            } => {
                if *batch_size == 0 || *n_train == 0 || *n_test == 0 {
                    return Err(NativeTaskError::InvalidShape(format!(
                        "task {tid:?} requires batch_size > 0, n_train > 0, and n_test > 0"
                    )));
                }
                if *is_reg && *n_out != 1 {
                    return Err(NativeTaskError::UnsupportedLayout(format!(
                        "task {tid:?} regression requires n_out == 1, got {n_out}"
                    )));
                }
                let x_tr_len = checked_mul_usize(*n_train, *d_in, "SklearnMlp2Layer x_train")?;
                let x_te_len = checked_mul_usize(*n_test, *d_in, "SklearnMlp2Layer x_test")?;
                let s_p1 = checked_add_usize(*steps, 1, "SklearnMlp2Layer steps + 1")?;
                let need_batch =
                    checked_mul_usize(s_p1, *batch_size, "SklearnMlp2Layer batch_indices")?;
                checked_byte_len::<f64>(x_tr_len, "SklearnMlp2Layer x_train")?;
                checked_byte_len::<f64>(x_te_len, "SklearnMlp2Layer x_test")?;
                checked_byte_len::<usize>(need_batch, "SklearnMlp2Layer batch_indices")?;

                require_exact_len(init_x.len(), dim, "init_x", tid)?;
                require_exact_len(x_train.len(), x_tr_len, "x_train", tid)?;
                require_exact_len(x_test.len(), x_te_len, "x_test", tid)?;
                require_exact_len(batch_indices.len(), need_batch, "batch_indices", tid)?;
                if *is_reg {
                    require_exact_len(y_train_reg.len(), *n_train, "y_train_reg", tid)?;
                    require_exact_len(y_test_reg.len(), *n_test, "y_test_reg", tid)?;
                } else {
                    require_exact_len(y_train_cls.len(), *n_train, "y_train_cls", tid)?;
                    require_exact_len(y_test_cls.len(), *n_test, "y_test_cls", tid)?;
                    if *n_out > 1 {
                        for (i, &yc) in y_train_cls.iter().enumerate() {
                            if yc < 0 || (yc as usize) >= *n_out {
                                return Err(NativeTaskError::DimensionMismatch(format!(
                                    "task {tid:?} y_train_cls[{i}]={yc} out of range 0..{n_out}"
                                )));
                            }
                        }
                        for (i, &yc) in y_test_cls.iter().enumerate() {
                            if yc < 0 || (yc as usize) >= *n_out {
                                return Err(NativeTaskError::DimensionMismatch(format!(
                                    "task {tid:?} y_test_cls[{i}]={yc} out of range 0..{n_out}"
                                )));
                            }
                        }
                    }
                }
                for (i, &row_idx) in batch_indices.iter().enumerate() {
                    if row_idx >= *n_train {
                        return Err(NativeTaskError::DimensionMismatch(format!(
                            "task {tid:?} batch_indices[{i}]={row_idx} >= n_train={n_train}"
                        )));
                    }
                }
            }
        }
        Ok(dim)
    }

    pub fn dim(&self) -> usize {
        self.checked_dim().unwrap_or(0)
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

pub fn eval_task_loss_and_grad(
    task: &NativeTaskSpec,
    x: &[f64],
    step: usize,
    grad: &mut [f64],
) -> Result<f64, NativeTaskError> {
    let dim = task.validate()?;
    if x.len() != dim || grad.len() != dim {
        return Err(NativeTaskError::DimensionMismatch(format!(
            "task {:?} expected vector length {dim}, got x={} grad={}",
            task.task_id(),
            x.len(),
            grad.len()
        )));
    }
    if step > task.steps() {
        return Err(NativeTaskError::DimensionMismatch(format!(
            "task {:?} step {step} exceeds configured steps {}",
            task.task_id(),
            task.steps()
        )));
    }
    Ok(task_loss_and_grad_validated(task, x, step, grad))
}

#[inline]
fn task_loss_and_grad_validated(
    task: &NativeTaskSpec,
    x: &[f64],
    step: usize,
    grad: &mut [f64],
) -> f64 {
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
        NativeTaskSpec::AnisoQuartic {
            dim,
            scales,
            x_star,
            ..
        } => {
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
        NativeTaskSpec::ShiftedGriewank {
            dim,
            shift,
            inv_sqrt,
            ..
        } => {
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
                    (del * if resid > 0.0 {
                        1.0
                    } else if resid < 0.0 {
                        -1.0
                    } else {
                        0.0
                    }) / n as f64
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
) -> Result<SingleTaskOutcome, NativeTaskError> {
    task.validate()?;
    if !lr.is_finite() {
        return Err(NativeTaskError::InvalidShape(format!(
            "task {:?} lr must be finite, got {lr}",
            task.task_id()
        )));
    }
    rollout_single_task_validated(prog, task, lr, max_steps_override, use_simd)
}

fn rollout_single_task_validated(
    prog: &CompiledProgram,
    task: &NativeTaskSpec,
    lr: f64,
    max_steps_override: Option<usize>,
    use_simd: bool,
) -> Result<SingleTaskOutcome, NativeTaskError> {
    let dim = task.checked_dim()?;
    if task.init_x().len() != dim {
        return Err(NativeTaskError::InternalInvariant(format!(
            "validated task {:?} init_x len {} != dim {dim}",
            task.task_id(),
            task.init_x().len()
        )));
    }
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
    let mut ws = VmWorkspace::try_new(dim, prog.n_regs)?;

    let init_loss = task_loss_and_grad_validated(task, &x, 0, &mut g);
    if !init_loss.is_finite() || g.iter().any(|z| !z.is_finite()) {
        return Ok(SingleTaskOutcome {
            score: 0.0,
            final_loss: f64::INFINITY,
            init_loss,
            diverged: true,
            test_metric: None,
        });
    }

    let mut losses = Vec::with_capacity(total_steps + 1);
    losses.push(init_loss);

    let step0 = step_vm_into(
        prog, &mut ws, &g, &x, &m, &v, &pg, &px, 1.0, lr, &mut nx, &mut nm, &mut nv, &mut delta,
        use_simd,
    );
    if step0.is_err() {
        return Ok(SingleTaskOutcome {
            score: 0.0,
            final_loss: f64::INFINITY,
            init_loss,
            diverged: true,
            test_metric: None,
        });
    }
    pg.copy_from_slice(&g);
    px.copy_from_slice(&x);
    x.copy_from_slice(&nx);
    m.copy_from_slice(&nm);
    v.copy_from_slice(&nv);

    let blowup_limit = 100.0f64.max(init_loss * 50.0 + 25.0);
    for step_idx in 1..total_steps {
        let loss_val = task_loss_and_grad_validated(task, &x, step_idx, &mut g);
        if !loss_val.is_finite() || g.iter().any(|z| !z.is_finite()) || loss_val > blowup_limit {
            return Ok(SingleTaskOutcome {
                score: 0.0,
                final_loss: f64::INFINITY,
                init_loss,
                diverged: true,
                test_metric: None,
            });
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
            return Ok(SingleTaskOutcome {
                score: 0.0,
                final_loss: f64::INFINITY,
                init_loss,
                diverged: true,
                test_metric: None,
            });
        }
        pg.copy_from_slice(&g);
        px.copy_from_slice(&x);
        x.copy_from_slice(&nx);
        m.copy_from_slice(&nm);
        v.copy_from_slice(&nv);
    }

    let final_l = task_loss_and_grad_validated(task, &x, total_steps, &mut g);
    if !final_l.is_finite() {
        return Ok(SingleTaskOutcome {
            score: 0.0,
            final_loss: f64::INFINITY,
            init_loss,
            diverged: true,
            test_metric: None,
        });
    }
    losses.push(final_l);

    let tail_start = losses.len().saturating_sub(5);
    let tail = &losses[tail_start..];
    let final_loss = tail.iter().sum::<f64>() / tail.len() as f64;
    if final_loss > init_loss * 2.0 + 1.0 {
        return Ok(SingleTaskOutcome {
            score: 0.0,
            final_loss,
            init_loss,
            diverged: true,
            test_metric: None,
        });
    }

    let eps = 1e-6;
    let log_init = (init_loss.max(0.0) + eps).ln_1p();
    let log_final = (final_loss.max(0.0) + eps).ln_1p();
    let loss_progress = ((log_init - log_final) / log_init.max(1e-6)).clamp(0.0, 1.0);

    let (score, test_metric) = match eval_task_test_metric(task, &x) {
        Some(tm) => {
            if !tm.is_finite() {
                return Ok(SingleTaskOutcome {
                    score: 0.0,
                    final_loss,
                    init_loss,
                    diverged: true,
                    test_metric: None,
                });
            }
            let s = 0.5 * loss_progress + 0.5 * tm.clamp(0.0, 1.0);
            (s, Some((tm * 1e6).round() / 1e6))
        }
        None => (loss_progress, None),
    };

    Ok(SingleTaskOutcome {
        score: (score * 1e6).round() / 1e6,
        final_loss: (final_loss * 1e6).round() / 1e6,
        init_loss: (init_loss * 1e6).round() / 1e6,
        diverged: false,
        test_metric,
    })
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
) -> Result<TaskSuiteEvalOutcome, NativeTaskError> {
    for task in tasks {
        task.validate()?;
    }
    for &lr in lrs {
        if !lr.is_finite() {
            return Err(NativeTaskError::InvalidShape(format!(
                "suite lr must be finite, got {lr}"
            )));
        }
    }
    evaluate_program_suite_validated(prog, tasks, lrs, max_steps_override, use_simd)
}

fn evaluate_program_suite_validated(
    prog: &CompiledProgram,
    tasks: &[NativeTaskSpec],
    lrs: &[f64],
    max_steps_override: Option<usize>,
    use_simd: bool,
) -> Result<TaskSuiteEvalOutcome, NativeTaskError> {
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
            let out = rollout_single_task_validated(prog, task, lr, max_steps_override, use_simd)?;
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

    Ok(TaskSuiteEvalOutcome {
        fitness: ((best_fitness.max(0.0)) * 1e6).round() / 1e6,
        best_lr,
        diverged_all: !any_non_div,
        per_task: best_details,
        per_lr_scores,
    })
}

pub fn evaluate_batch_rayon(
    progs: &[CompiledProgram],
    tasks: &[NativeTaskSpec],
    lrs: &[f64],
    max_steps_override: Option<usize>,
    workers: usize,
    use_simd: bool,
) -> Result<Vec<TaskSuiteEvalOutcome>, AlgIRError> {
    for task in tasks {
        task.validate()?;
    }
    for &lr in lrs {
        if !lr.is_finite() {
            return Err(AlgIRError::Task(NativeTaskError::InvalidShape(format!(
                "suite lr must be finite, got {lr}"
            ))));
        }
    }
    let pool = get_or_create_rayon_pool(workers)
        .map_err(|e| AlgIRError::Task(NativeTaskError::InternalInvariant(format!("{e}"))))?;
    let outcomes: Vec<Result<TaskSuiteEvalOutcome, NativeTaskError>> = pool.install(|| {
        progs
            .par_iter()
            .map(|p| evaluate_program_suite_validated(p, tasks, lrs, max_steps_override, use_simd))
            .collect()
    });
    outcomes
        .into_iter()
        .collect::<Result<Vec<_>, NativeTaskError>>()
        .map_err(AlgIRError::Task)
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
    pub horizon_stability: f64,
    pub aniso_equalization: f64,
    pub failure_reason: Option<String>,
}

impl NativeProbeResult {
    fn invalid(reason: impl Into<String>) -> Self {
        Self {
            valid: false,
            behavioral_hash: String::new(),
            descriptor: [0.0; 4],
            scale_stability: 0.0,
            horizon_stability: 0.0,
            aniso_equalization: 0.0,
            failure_reason: Some(reason.into()),
        }
    }
}

pub fn extract_features_from_ir(spec: &IrProgramSpec, probe: &NativeProbeResult) -> [f64; 18] {
    fn count_ops(node: &IrNodeSpec, counts: &mut [f64; 8]) {
        let idx = match node.op.as_str() {
            "add" | "sub" | "neg" => 0,
            "mul" | "square" => 1,
            "div" | "div_pos" | "safe_div" => 2,
            "rsqrt_safe" | "sqrt_abs" | "exp_neg" | "log1p_abs" => 3,
            "sign" | "tanh" | "softsign" | "clip_unit" | "clip_sym" => 4,
            "abs" | "max" | "min" | "rms_norm" | "mean_abs" | "max_abs" | "mean_dot" => 5,
            "lerp" => 6,
            _ => 7,
        };
        counts[idx] += 1.0;
        for a in &node.args {
            count_ops(a, counts);
        }
    }
    let mn = spec.m_expr.node_count();
    let vn = spec.v_expr.node_count();
    let dn = spec.delta_expr.node_count();
    let tot = (mn + vn + dn).max(1) as f64;
    let mut op_counts = [0.0f64; 8];
    count_ops(&spec.m_expr, &mut op_counts);
    count_ops(&spec.v_expr, &mut op_counts);
    count_ops(&spec.delta_expr, &mut op_counts);
    [
        probe.descriptor[0],
        probe.descriptor[1],
        probe.descriptor[2],
        probe.descriptor[3],
        probe.scale_stability,
        probe.horizon_stability,
        probe.aniso_equalization,
        (mn as f64 / 20.0).min(1.0),
        (vn as f64 / 20.0).min(1.0),
        (dn as f64 / 20.0).min(1.0),
        op_counts[0] / tot,
        op_counts[1] / tot,
        op_counts[2] / tot,
        op_counts[3] / tot,
        op_counts[4] / tot,
        op_counts[5] / tot,
        op_counts[6] / tot,
        op_counts[7] / tot,
    ]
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
    if dim == 0 || sym_grad.len() != dim {
        return NativeProbeResult::invalid(
            "InvalidProbeShape: empty init_x or mismatched sym_grad",
        );
    }
    for (label, grads) in [
        ("small", small_grads),
        ("aniso", aniso_grads),
        ("osc", osc_grads),
    ] {
        for g in grads {
            if g.len() != dim {
                return NativeProbeResult::invalid(format!(
                    "InvalidProbeShape: trajectory {label} grad len {} != dim {dim}",
                    g.len()
                ));
            }
        }
    }
    let mut ws = match VmWorkspace::try_new(dim, prog.n_regs) {
        Ok(w) => w,
        Err(e) => return NativeProbeResult::invalid(format!("{e}")),
    };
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
                return NativeProbeResult::invalid(format!("{e}"));
            }
            pg.copy_from_slice(g);
            px.copy_from_slice(&x);
            x.copy_from_slice(&nx);
            m.copy_from_slice(&nm);
            v.copy_from_slice(&nv);

            let mags_str = delta
                .iter()
                .map(|&d| {
                    let s = if d > 0.0 {
                        1.0
                    } else if d < 0.0 {
                        -1.0
                    } else {
                        0.0
                    };
                    let raw = s * d.abs().ln_1p();
                    let r = (raw * 1000.0).round_ties_even() / 1000.0;
                    if r == 0.0 {
                        if r.is_sign_negative() {
                            "-0.0".to_string()
                        } else {
                            "0.0".to_string()
                        }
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

            let mut uniq: Vec<i64> = delta
                .iter()
                .map(|d| (d.abs() * 1000.0).round() as i64)
                .collect();
            uniq.sort_unstable();
            uniq.dedup();
            let sign_dom = 1.0
                - (((uniq.len().saturating_sub(1)) as f64) / dim.saturating_sub(1).max(1) as f64)
                    .min(1.0);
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
        return NativeProbeResult::invalid("InertZeroUpdate");
    }

    // Origin zero-grad stationarity check
    let zeros = vec![0.0f64; dim];
    if step_vm_into(
        prog, &mut ws, &zeros, &zeros, &zeros, &zeros, &zeros, &zeros, 1.0, 0.03, &mut nx, &mut nm,
        &mut nv, &mut delta, false,
    )
    .is_err()
    {
        return NativeProbeResult::invalid("ZeroGradDiverged");
    }
    let max_d0 = delta.iter().map(|z| z.abs()).fold(0.0f64, f64::max);
    if max_d0 > 1e-3 {
        return NativeProbeResult::invalid("NonStationaryAtZeroGrad");
    }

    // Two-step symmetric alignment (+g and -g)
    let neg_sym: Vec<f64> = sym_grad.iter().map(|z| -z).collect();
    let align_ok = (|| -> Option<(f64, f64)> {
        let mut x = zeros.clone();
        let mut m = zeros.clone();
        let mut v = zeros.clone();
        let mut pg = zeros.clone();
        let mut px = zeros.clone();
        step_vm_into(
            prog, &mut ws, sym_grad, &x, &m, &v, &pg, &px, 1.0, 0.03, &mut nx, &mut nm, &mut nv,
            &mut delta, false,
        )
        .ok()?;
        let dp1 = delta.clone();
        pg.copy_from_slice(sym_grad);
        px.copy_from_slice(&x);
        x.copy_from_slice(&nx);
        m.copy_from_slice(&nm);
        v.copy_from_slice(&nv);
        step_vm_into(
            prog, &mut ws, sym_grad, &x, &m, &v, &pg, &px, 2.0, 0.03, &mut nx, &mut nm, &mut nv,
            &mut delta, false,
        )
        .ok()?;
        let dp_sum: Vec<f64> = dp1.iter().zip(delta.iter()).map(|(a, b)| a + b).collect();

        let mut x2 = zeros.clone();
        let mut m2 = zeros.clone();
        let mut v2 = zeros.clone();
        let mut pg2 = zeros.clone();
        let mut px2 = zeros.clone();
        step_vm_into(
            prog, &mut ws, &neg_sym, &x2, &m2, &v2, &pg2, &px2, 1.0, 0.03, &mut nx, &mut nm,
            &mut nv, &mut delta, false,
        )
        .ok()?;
        let dn1 = delta.clone();
        pg2.copy_from_slice(&neg_sym);
        px2.copy_from_slice(&x2);
        x2.copy_from_slice(&nx);
        m2.copy_from_slice(&nm);
        v2.copy_from_slice(&nv);
        step_vm_into(
            prog, &mut ws, &neg_sym, &x2, &m2, &v2, &pg2, &px2, 2.0, 0.03, &mut nx, &mut nm,
            &mut nv, &mut delta, false,
        )
        .ok()?;
        let dn_sum: Vec<f64> = dn1.iter().zip(delta.iter()).map(|(a, b)| a + b).collect();

        let norm_g = sym_grad.iter().map(|z| z * z).sum::<f64>().sqrt();
        let norm_p = dp_sum.iter().map(|z| z * z).sum::<f64>().sqrt();
        let norm_n = dn_sum.iter().map(|z| z * z).sum::<f64>().sqrt();
        let dot_p: f64 = dp_sum.iter().zip(sym_grad.iter()).map(|(a, b)| a * b).sum();
        let dot_n: f64 = dn_sum.iter().zip(neg_sym.iter()).map(|(a, b)| a * b).sum();
        Some((
            dot_p / (norm_p * norm_g + 1e-12),
            dot_n / (norm_n * norm_g + 1e-12),
        ))
    })();

    match align_ok {
        Some((ap, an)) if ap > 1e-3 && an > 1e-3 => {}
        _ => {
            return NativeProbeResult::invalid("AsymmetricOrNonDescent");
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
            prog, &mut ws, &high_g, &xh, &mh, &vh, &pgh, &pxh, 1.0, 0.1, &mut nx, &mut nm, &mut nv,
            &mut delta, false,
        );
        match ok_scale {
            Err(_) => {
                return NativeProbeResult::invalid("Scale100xDivergence");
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
                    return NativeProbeResult::invalid("Scale100xStep2Divergence");
                }
            }
        }
    }

    // V7.2 long-horizon stability & post-convergence stationarity probe (universal math property):
    // 20 steps decaying gradient g_k = 0.85^k * sym_grad (t=1..20) + 5 zero-grad steps (t=21..25)
    let horizon_stability = {
        let mut xh = init_x.to_vec();
        let mut mh = zeros.clone();
        let mut vh = zeros.clone();
        let mut pgh = zeros.clone();
        let mut pxh = xh.clone();
        let mut first_rms = 0.0f64;
        let mut max_mid_rms = 0.0f64;
        let mut post_zero_rms = 0.0f64;
        let mut cur_g = vec![0.0f64; dim];
        for step_k in 0..25usize {
            if step_k < 20 {
                let decay = 0.85f64.powi(step_k as i32);
                for j in 0..dim {
                    cur_g[j] = sym_grad[j] * decay;
                }
            } else {
                for j in 0..dim {
                    cur_g[j] = 0.0;
                }
            }
            if step_vm_into(
                prog,
                &mut ws,
                &cur_g,
                &xh,
                &mh,
                &vh,
                &pgh,
                &pxh,
                (step_k + 1) as f64,
                0.05,
                &mut nx,
                &mut nm,
                &mut nv,
                &mut delta,
                false,
            )
            .is_err()
            {
                return NativeProbeResult::invalid("HorizonDivergence");
            }
            let rms = (delta.iter().map(|z| z * z).sum::<f64>() / dim as f64).sqrt();
            if step_k == 0 {
                first_rms = rms;
            } else if step_k < 20 {
                if rms > max_mid_rms {
                    max_mid_rms = rms;
                }
            } else if step_k == 24 {
                post_zero_rms = rms;
            }
            pgh.copy_from_slice(&cur_g);
            pxh.copy_from_slice(&xh);
            xh.copy_from_slice(&nx);
            mh.copy_from_slice(&nm);
            vh.copy_from_slice(&nv);
        }
        let denom = first_rms + 1e-6;
        let drift_pen = (post_zero_rms / denom).min(20.0);
        let growth_pen = ((max_mid_rms / denom) - 2.0).max(0.0).min(20.0);
        1.0 / (1.0 + 0.5 * drift_pen + 0.25 * growth_pen)
    };

    // V7.2 anisotropic coordinate equalization feature from existing `deltas_large` (zero extra steps)
    let aniso_equalization = if deltas_large.is_empty() {
        0.0
    } else {
        let mut eq_sum = 0.0;
        for d in &deltas_large {
            let max_a = d.iter().map(|z| z.abs()).fold(0.0f64, f64::max);
            let mean_a = d.iter().map(|z| z.abs()).sum::<f64>() / dim.max(1) as f64;
            eq_sum += (mean_a / (max_a + 1e-8)).clamp(0.0, 1.0);
        }
        eq_sum / deltas_large.len() as f64
    };

    let joined = signatures.join("|");
    let mut hasher = Sha256::new();
    hasher.update(joined.as_bytes());
    let b_hash = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();

    let complexity_norm = (((total_nodes as f64) - 3.0) / 45.0).clamp(0.0, 1.0);
    let sign_dominance =
        sign_match_scores.iter().sum::<f64>() / sign_match_scores.len().max(1) as f64;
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
        horizon_stability: round4(horizon_stability),
        aniso_equalization: round4(aniso_equalization),
        failure_reason: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_instr(
        op: u8,
        out_v: bool,
        a_v: bool,
        b_v: bool,
        out_r: i32,
        a_r: i32,
        b_r: i32,
        c_r: i32,
        imm: f64,
    ) -> [u8; 32] {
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
    fn rejects_malformed_bytecode_arguments_flags_and_registers() {
        let parse = |bytes: &[u8], m_reg: usize, m_is_vec: bool| {
            CompiledProgram::from_code_bytes(
                bytes,
                1,
                0,
                0,
                m_reg,
                REG_G,
                REG_G,
                m_is_vec,
                true,
                true,
                NUM_FIXED_REGS + 1,
            )
        };

        let missing_arg = pack_instr(2, true, true, false, 10, -1, -1, -1, 0.0);
        assert!(parse(&missing_arg, 10, true).is_err());

        let mut invalid_flag = pack_instr(2, true, true, false, 10, REG_G as i32, -1, -1, 0.0);
        invalid_flag[2] = 2;
        assert!(parse(&invalid_flag, 10, true).is_err());

        let wrong_output_type = pack_instr(2, false, true, false, 10, REG_G as i32, -1, -1, 0.0);
        assert!(parse(&wrong_output_type, 10, false).is_err());

        let out_of_order = pack_instr(2, true, true, false, 11, REG_G as i32, -1, -1, 0.0);
        assert!(parse(&out_of_order, 10, true).is_err());

        let unknown_operator = pack_instr(25, true, true, false, 10, REG_G as i32, -1, -1, 0.0);
        assert!(parse(&unknown_operator, 10, true).is_err());

        let mut nonzero_reserved = pack_instr(2, true, true, false, 10, REG_G as i32, -1, -1, 0.0);
        nonzero_reserved[20] = 1;
        assert!(parse(&nonzero_reserved, 10, true).is_err());
    }

    #[test]
    fn rayon_pool_rejects_unbounded_worker_requests() {
        assert!(get_or_create_rayon_pool(MAX_RAYON_WORKERS + 1).is_err());
        assert!(get_or_create_rayon_pool(usize::MAX).is_err());
    }

    #[test]
    fn scalar_and_simd_parity_sgd_div_pos() {
        // delta = div_pos(g, rms_norm(g))
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&pack_instr(1, false, false, false, 10, -1, -1, -1, 0.0)); // v = 0
        bytes.extend_from_slice(&pack_instr(
            13,
            false,
            true,
            false,
            11,
            REG_G as i32,
            -1,
            -1,
            0.0,
        )); // rms_norm(g)
        bytes.extend_from_slice(&pack_instr(
            20,
            true,
            true,
            false,
            12,
            REG_G as i32,
            11,
            -1,
            0.0,
        )); // div_pos(g, r11)
        let prog =
            CompiledProgram::from_code_bytes(&bytes, 0, 1, 2, REG_G, 10, 12, true, false, true, 13)
                .unwrap();

        let dim = 64;
        let g: Vec<f64> = (0..dim).map(|i| ((i as f64) - 31.5) * 0.1).collect();
        let x: Vec<f64> = (0..dim).map(|i| (i as f64) * 0.05).collect();
        let zeros = vec![0.0; dim];

        let mut ws1 = VmWorkspace::new(dim, prog.n_regs);
        let mut ws2 = VmWorkspace::new(dim, prog.n_regs);
        let (mut ox1, mut om1, mut ov1, mut od1) =
            (zeros.clone(), zeros.clone(), zeros.clone(), zeros.clone());
        let (mut ox2, mut om2, mut ov2, mut od2) =
            (zeros.clone(), zeros.clone(), zeros.clone(), zeros.clone());

        step_vm_into(
            &prog, &mut ws1, &g, &x, &zeros, &zeros, &zeros, &zeros, 1.0, 0.03, &mut ox1, &mut om1,
            &mut ov1, &mut od1, false,
        )
        .unwrap();
        step_vm_into(
            &prog, &mut ws2, &g, &x, &zeros, &zeros, &zeros, &zeros, 1.0, 0.03, &mut ox2, &mut om2,
            &mut ov2, &mut od2, true,
        )
        .unwrap();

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
        assert!(step_vm_into(
            &prog, &mut ws, &g, &x, &x, &x, &x, &x, 1.0, 0.1, &mut out, &mut om, &mut ov, &mut od,
            false
        )
        .is_err());
    }

    #[test]
    fn ir_compiler_matches_packed_bytecode_parity() {
        let ir_json = r#"{
            "name": "test_rms_sgd",
            "m_expr": {"op": "var", "type": "vec", "name": "g"},
            "v_expr": {"op": "const", "type": "scalar", "value": 0.0},
            "delta_expr": {
                "op": "div_pos", "type": "vec",
                "args": [
                    {"op": "var", "type": "vec", "name": "g"},
                    {"op": "rms_norm", "type": "scalar", "args": [{"op": "var", "type": "vec", "name": "g"}]}
                ]
            }
        }"#;
        let spec: IrProgramSpec = serde_json::from_str(ir_json).unwrap();
        let prog_ir = CompiledProgram::from_ir_program(&spec).unwrap();

        let mut bytes = Vec::new();
        bytes.extend_from_slice(&pack_instr(1, false, false, false, 10, -1, -1, -1, 0.0));
        bytes.extend_from_slice(&pack_instr(
            13,
            false,
            true,
            false,
            11,
            REG_G as i32,
            -1,
            -1,
            0.0,
        ));
        bytes.extend_from_slice(&pack_instr(
            20,
            true,
            true,
            false,
            12,
            REG_G as i32,
            11,
            -1,
            0.0,
        ));
        let prog_bc =
            CompiledProgram::from_code_bytes(&bytes, 0, 1, 2, REG_G, 10, 12, true, false, true, 13)
                .unwrap();

        let dim = 32;
        let g: Vec<f64> = (0..dim).map(|i| ((i as f64) - 15.5) * 0.2).collect();
        let x: Vec<f64> = (0..dim).map(|i| (i as f64) * 0.1).collect();
        let zeros = vec![0.0; dim];
        let mut ws1 = VmWorkspace::new(dim, prog_ir.n_regs);
        let mut ws2 = VmWorkspace::new(dim, prog_bc.n_regs);
        let (mut ox1, mut om1, mut ov1, mut od1) =
            (zeros.clone(), zeros.clone(), zeros.clone(), zeros.clone());
        let (mut ox2, mut om2, mut ov2, mut od2) =
            (zeros.clone(), zeros.clone(), zeros.clone(), zeros.clone());
        step_vm_into(
            &prog_ir, &mut ws1, &g, &x, &zeros, &zeros, &zeros, &zeros, 1.0, 0.03, &mut ox1,
            &mut om1, &mut ov1, &mut od1, true,
        )
        .unwrap();
        step_vm_into(
            &prog_bc, &mut ws2, &g, &x, &zeros, &zeros, &zeros, &zeros, 1.0, 0.03, &mut ox2,
            &mut om2, &mut ov2, &mut od2, true,
        )
        .unwrap();
        for i in 0..dim {
            assert!((ox1[i] - ox2[i]).abs() < 1e-15);
            assert!((od1[i] - od2[i]).abs() < 1e-15);
        }
    }

    #[test]
    fn boundary_sizes_unaligned_and_multi_isa_parity() {
        let ir_json = r#"{
            "name": "test_add_mul_div",
            "m_expr": {"op": "add", "type": "vec", "args": [{"op": "var", "type": "vec", "name": "g"}, {"op": "var", "type": "vec", "name": "m"}]},
            "v_expr": {"op": "mul", "type": "vec", "args": [{"op": "var", "type": "vec", "name": "g"}, {"op": "var", "type": "vec", "name": "g"}]},
            "delta_expr": {"op": "div_pos", "type": "vec", "args": [{"op": "var", "type": "vec", "name": "m"}, {"op": "var", "type": "vec", "name": "v"}]}
        }"#;
        let spec: IrProgramSpec = serde_json::from_str(ir_json).unwrap();
        let prog = CompiledProgram::from_ir_program(&spec).unwrap();
        let mut isas = vec![SimdIsa::Scalar];
        if is_simd_isa_supported(SimdIsa::Sse42) {
            isas.push(SimdIsa::Sse42);
        }
        if is_simd_isa_supported(SimdIsa::Avx2Fma) {
            isas.push(SimdIsa::Avx2Fma);
        }
        if is_simd_isa_supported(SimdIsa::Avx512f) {
            isas.push(SimdIsa::Avx512f);
        }
        if is_simd_isa_supported(SimdIsa::Neon) {
            isas.push(SimdIsa::Neon);
        }
        for dim in [
            1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 1025,
        ] {
            // Unaligned sub-slices (offset +1 element = +8 bytes; forces unaligned pointer loads)
            let g_raw: Vec<f64> = (0..dim + 2).map(|i| ((i as f64) - 5.25) * 0.13).collect();
            let x_raw: Vec<f64> = (0..dim + 2).map(|i| ((i as f64) + 1.1) * 0.07).collect();
            let z = vec![0.0; dim + 2];
            let g = &g_raw[1..1 + dim];
            let x = &x_raw[1..1 + dim];
            let zeros = &z[1..1 + dim];

            let mut ws_ref = VmWorkspace::new(dim, prog.n_regs);
            let (mut ox_ref, mut om_ref, mut ov_ref, mut od_ref) = (
                vec![0.0; dim],
                vec![0.0; dim],
                vec![0.0; dim],
                vec![0.0; dim],
            );
            step_vm_into_isa(
                &prog,
                &mut ws_ref,
                g,
                x,
                zeros,
                zeros,
                zeros,
                zeros,
                2.0,
                0.05,
                &mut ox_ref,
                &mut om_ref,
                &mut ov_ref,
                &mut od_ref,
                Some(SimdIsa::Scalar),
            )
            .unwrap();

            for &isa in &isas {
                let mut ws = VmWorkspace::new(dim, prog.n_regs);
                let (mut ox, mut om, mut ov, mut od) = (
                    vec![0.0; dim],
                    vec![0.0; dim],
                    vec![0.0; dim],
                    vec![0.0; dim],
                );
                step_vm_into_isa(
                    &prog,
                    &mut ws,
                    g,
                    x,
                    zeros,
                    zeros,
                    zeros,
                    zeros,
                    2.0,
                    0.05,
                    &mut ox,
                    &mut om,
                    &mut ov,
                    &mut od,
                    Some(isa),
                )
                .unwrap();
                for i in 0..dim {
                    assert!(
                        (ox[i] - ox_ref[i]).abs() < 1e-12,
                        "dim={dim} isa={isa:?} idx={i}"
                    );
                    assert!(
                        (om[i] - om_ref[i]).abs() < 1e-12,
                        "dim={dim} isa={isa:?} idx={i}"
                    );
                    assert!(
                        (ov[i] - ov_ref[i]).abs() < 1e-12,
                        "dim={dim} isa={isa:?} idx={i}"
                    );
                    assert!(
                        (od[i] - od_ref[i]).abs() < 1e-12,
                        "dim={dim} isa={isa:?} idx={i}"
                    );
                }
            }
        }
        // Length 0 must return error safely
        let mut ws0 = VmWorkspace::new(1, prog.n_regs);
        let empty: [f64; 0] = [];
        let mut eout: [f64; 0] = [];
        let mut em: [f64; 0] = [];
        let mut ev: [f64; 0] = [];
        let mut ed: [f64; 0] = [];
        assert!(step_vm_into(
            &prog, &mut ws0, &empty, &empty, &empty, &empty, &empty, &empty, 1.0, 0.1, &mut eout,
            &mut em, &mut ev, &mut ed, true
        )
        .is_err());
    }

    #[test]
    fn f32_adam_partition_matches_scalar_reference() {
        let n = 1031usize;
        let x_init: Vec<f32> = (0..n).map(|i| ((i % 251) as f32 - 125.0) * 0.01).collect();
        let g_in: Vec<f32> = (0..n).map(|i| ((i % 193) as f32 - 96.0) * 0.02).collect();
        let mut out_par = vec![0.0f32; n];
        run_adam_partition_f32(&x_init, &g_in, 20, 0.03, 0.9, 0.999, 1e-8, &mut out_par, 2)
            .unwrap();
        let mut out_seq = vec![0.0f32; n];
        run_adam_partition_f32(&x_init, &g_in, 20, 0.03, 0.9, 0.999, 1e-8, &mut out_seq, 1)
            .unwrap();
        for i in 0..n {
            assert!((out_par[i] - out_seq[i]).abs() < 1e-6, "idx={i}");
        }
    }

    fn make_sgd_program() -> CompiledProgram {
        let ir_json = r#"{
            "name": "test_sgd_valid",
            "m_expr": {"op": "var", "type": "vec", "name": "g"},
            "v_expr": {"op": "const", "type": "scalar", "value": 0.0},
            "delta_expr": {"op": "var", "type": "vec", "name": "g"}
        }"#;
        let spec: IrProgramSpec = serde_json::from_str(ir_json).unwrap();
        CompiledProgram::from_ir_program(&spec).unwrap()
    }

    #[test]
    fn compiled_program_rejects_malformed_operator_arity_and_type() {
        let malformed = r#"{
            "name": "malformed_add",
            "m_expr": {"op": "add", "type": "scalar", "args": [
                {"op": "var", "type": "scalar", "name": "lr"}
            ]},
            "v_expr": {"op": "const", "type": "scalar", "value": 0.0},
            "delta_expr": {"op": "var", "type": "vec", "name": "g"}
        }"#;
        let spec: IrProgramSpec = serde_json::from_str(malformed).unwrap();
        let err = CompiledProgram::from_ir_program(&spec).unwrap_err();
        assert!(err.to_string().contains("requires 2 args"), "{err}");

        let wrong_var_type = r#"{
            "name": "wrong_var_type",
            "m_expr": {"op": "var", "type": "scalar", "name": "g"},
            "v_expr": {"op": "const", "type": "scalar", "value": 0.0},
            "delta_expr": {"op": "var", "type": "vec", "name": "g"}
        }"#;
        let spec: IrProgramSpec = serde_json::from_str(wrong_var_type).unwrap();
        let err = CompiledProgram::from_ir_program(&spec).unwrap_err();
        assert!(err.to_string().contains("requires type=vec"), "{err}");
    }

    #[test]
    fn native_task_validation_rejects_malformed_and_overflow_inputs() {
        let prog = make_sgd_program();

        // 1. Short / empty slices
        let short_quad = NativeTaskSpec::Quadratic {
            task_id: "q_short".into(),
            dim: 4,
            steps: 5,
            init_x: vec![0.1; 4],
            hess_row_major: vec![1.0; 15],
            x_star: vec![0.0; 4],
            drift_rate: 0.0,
            noise_flat: vec![],
        };
        assert!(matches!(
            short_quad.validate(),
            Err(NativeTaskError::BufferLengthMismatch(_))
        ));
        assert!(matches!(
            rollout_single_task(&prog, &short_quad, 0.01, None, true),
            Err(NativeTaskError::BufferLengthMismatch(_))
        ));

        let empty_quad = NativeTaskSpec::Quadratic {
            task_id: "q_empty".into(),
            dim: 4,
            steps: 2,
            init_x: vec![],
            hess_row_major: vec![1.0; 16],
            x_star: vec![0.0; 4],
            drift_rate: 0.0,
            noise_flat: vec![],
        };
        assert!(matches!(
            empty_quad.validate(),
            Err(NativeTaskError::BufferLengthMismatch(_))
        ));

        // Short noise_flat
        let short_noise = NativeTaskSpec::Quadratic {
            task_id: "q_noise".into(),
            dim: 2,
            steps: 3,
            init_x: vec![0.1; 2],
            hess_row_major: vec![1.0, 0.0, 0.0, 1.0],
            x_star: vec![0.0; 2],
            drift_rate: 0.0,
            noise_flat: vec![0.0; 7],
        };
        assert!(matches!(
            short_noise.validate(),
            Err(NativeTaskError::BufferLengthMismatch(_))
        ));

        // 2. Zero and invalid dimensions
        let zero_dim = NativeTaskSpec::Rosenbrock {
            task_id: "r_zero".into(),
            dim: 0,
            steps: 2,
            init_x: vec![],
        };
        assert!(matches!(
            zero_dim.validate(),
            Err(NativeTaskError::InvalidShape(_))
        ));

        let bad_delta = NativeTaskSpec::HuberSparse {
            task_id: "h_delta".into(),
            n_samples: 2,
            dim: 2,
            steps: 2,
            init_x: vec![0.0; 2],
            x_mat: vec![1.0; 4],
            y_vec: vec![0.0; 2],
            delta: -1.0,
        };
        assert!(matches!(
            bad_delta.validate(),
            Err(NativeTaskError::InvalidShape(_))
        ));

        let nan_lr = NativeTaskSpec::Rosenbrock {
            task_id: "r_ok".into(),
            dim: 2,
            steps: 2,
            init_x: vec![0.5, -0.5],
        };
        assert!(matches!(
            rollout_single_task(&prog, &nan_lr, f64::NAN, None, false),
            Err(NativeTaskError::InvalidShape(_))
        ));

        // 3. Overflowing shape products & VmWorkspace overflow
        let ov_quad = NativeTaskSpec::Quadratic {
            task_id: "q_ov".into(),
            dim: usize::MAX,
            steps: 1,
            init_x: vec![],
            hess_row_major: vec![],
            x_star: vec![],
            drift_rate: 0.0,
            noise_flat: vec![],
        };
        assert!(matches!(
            ov_quad.validate(),
            Err(NativeTaskError::SizeOverflow(_))
        ));

        let ov_mf = NativeTaskSpec::MatrixFactorization {
            task_id: "mf_ov".into(),
            m_rows: usize::MAX / 2,
            rank: 4,
            steps: 1,
            init_x: vec![],
            m_target: vec![],
        };
        assert!(matches!(
            ov_mf.validate(),
            Err(NativeTaskError::SizeOverflow(_))
        ));

        let ov_mlp = NativeTaskSpec::SklearnMlp2Layer {
            task_id: "mlp_ov".into(),
            d_in: usize::MAX / 2,
            hidden: 4,
            n_out: 2,
            is_reg: false,
            batch_size: 1,
            n_train: 1,
            n_test: 1,
            steps: 1,
            init_x: vec![],
            x_train: vec![],
            y_train_reg: vec![],
            y_train_cls: vec![],
            x_test: vec![],
            y_test_reg: vec![],
            y_test_cls: vec![],
            batch_indices: vec![],
        };
        assert!(matches!(
            ov_mlp.validate(),
            Err(NativeTaskError::SizeOverflow(_))
        ));
        assert!(matches!(
            VmWorkspace::try_new(usize::MAX, 20),
            Err(NativeTaskError::SizeOverflow(_))
        ));

        // 4. Unsupported valid layouts
        let big_cls = NativeTaskSpec::Softmax4Class {
            task_id: "sm_17".into(),
            n_samples: 1,
            dim_in: 2,
            n_cls: 17,
            steps: 1,
            init_x: vec![0.0; 51],
            x_mat: vec![0.0; 2],
            y_idx: vec![0],
        };
        assert!(matches!(
            big_cls.validate(),
            Err(NativeTaskError::UnsupportedLayout(_))
        ));

        let reg_multi_out = NativeTaskSpec::SklearnMlp2Layer {
            task_id: "mlp_reg2".into(),
            d_in: 2,
            hidden: 2,
            n_out: 2,
            is_reg: true,
            batch_size: 1,
            n_train: 1,
            n_test: 1,
            steps: 1,
            init_x: vec![0.0; 12],
            x_train: vec![0.0; 2],
            y_train_reg: vec![0.0; 1],
            y_train_cls: vec![],
            x_test: vec![0.0; 2],
            y_test_reg: vec![0.0; 1],
            y_test_cls: vec![],
            batch_indices: vec![0, 0],
        };
        assert!(matches!(
            reg_multi_out.validate(),
            Err(NativeTaskError::UnsupportedLayout(_))
        ));

        // 5. Dimension mismatches & out-of-range indices
        let bad_y_idx = NativeTaskSpec::Softmax4Class {
            task_id: "sm_idx".into(),
            n_samples: 1,
            dim_in: 2,
            n_cls: 4,
            steps: 1,
            init_x: vec![0.0; 12],
            x_mat: vec![0.1, 0.2],
            y_idx: vec![4],
        };
        assert!(matches!(
            bad_y_idx.validate(),
            Err(NativeTaskError::DimensionMismatch(_))
        ));

        let bad_batch_idx = NativeTaskSpec::SklearnMlp2Layer {
            task_id: "mlp_bidx".into(),
            d_in: 2,
            hidden: 2,
            n_out: 1,
            is_reg: false,
            batch_size: 1,
            n_train: 2,
            n_test: 1,
            steps: 1,
            init_x: vec![0.0; 9],
            x_train: vec![0.0; 4],
            y_train_reg: vec![],
            y_train_cls: vec![0, 1],
            x_test: vec![0.0; 2],
            y_test_reg: vec![],
            y_test_cls: vec![0],
            batch_indices: vec![0, 2],
        };
        assert!(matches!(
            bad_batch_idx.validate(),
            Err(NativeTaskError::DimensionMismatch(_))
        ));

        // eval_task_loss_and_grad mismatched slice lengths
        let ok_task = NativeTaskSpec::Rosenbrock {
            task_id: "rb_ok".into(),
            dim: 3,
            steps: 2,
            init_x: vec![0.5, -0.5, 0.25],
        };
        let mut short_grad = vec![0.0; 2];
        assert!(matches!(
            eval_task_loss_and_grad(&ok_task, &[0.1, 0.2, 0.3], 0, &mut short_grad),
            Err(NativeTaskError::DimensionMismatch(_))
        ));

        // Behavioral probe mismatched slices must fail closed without panicking
        let bad_probe = behavioral_probe_native(&prog, 3, &[], &[], &[], &[], &[], true);
        assert!(!bad_probe.valid);
        let mismatch_probe = behavioral_probe_native(
            &prog,
            3,
            &[0.1, 0.2],
            &[vec![0.1]],
            &[],
            &[],
            &[0.1, 0.2],
            true,
        );
        assert!(!mismatch_probe.valid);
    }

    #[test]
    fn native_task_validation_rejects_zero_and_unbounded_steps() {
        let zero_steps = NativeTaskSpec::Rosenbrock {
            task_id: "zero_steps".into(),
            dim: 1,
            steps: 0,
            init_x: vec![0.0],
        };
        assert!(matches!(
            zero_steps.validate(),
            Err(NativeTaskError::InvalidShape(message)) if message.contains("at least one")
        ));

        let unbounded_steps = NativeTaskSpec::Quadratic {
            task_id: "unbounded_steps".into(),
            dim: 1,
            steps: usize::MAX,
            init_x: vec![0.0],
            hess_row_major: vec![1.0],
            x_star: vec![0.0],
            drift_rate: 0.0,
            noise_flat: vec![],
        };
        assert!(matches!(
            unbounded_steps.validate(),
            Err(NativeTaskError::InvalidShape(message)) if message.contains("exceeds the maximum")
        ));
    }

    #[test]
    fn native_task_all_variants_valid_scalar_and_simd_parity() {
        let prog = make_sgd_program();
        let tasks = vec![
            NativeTaskSpec::Quadratic {
                task_id: "t_quad".into(),
                dim: 8,
                steps: 4,
                init_x: vec![1.0; 8],
                hess_row_major: (0..64)
                    .map(|k| if k / 8 == k % 8 { 2.0 } else { 0.0 })
                    .collect(),
                x_star: vec![0.0; 8],
                drift_rate: 0.01,
                noise_flat: vec![0.01; 5 * 8],
            },
            NativeTaskSpec::Rosenbrock {
                task_id: "t_rb".into(),
                dim: 8,
                steps: 4,
                init_x: vec![-0.5; 8],
            },
            NativeTaskSpec::Rastrigin {
                task_id: "t_rast".into(),
                dim: 8,
                steps: 4,
                init_x: vec![0.4; 8],
                shift: vec![0.1; 8],
            },
            NativeTaskSpec::AnisoQuartic {
                task_id: "t_aq".into(),
                dim: 8,
                steps: 4,
                init_x: vec![0.6; 8],
                scales: (1..=8).map(|i| i as f64).collect(),
                x_star: vec![0.0; 8],
            },
            NativeTaskSpec::SaddleChain {
                task_id: "t_sc".into(),
                dim: 8,
                steps: 4,
                init_x: vec![0.3; 8],
            },
            NativeTaskSpec::ShiftedGriewank {
                task_id: "t_sg".into(),
                dim: 8,
                steps: 4,
                init_x: vec![0.5; 8],
                shift: vec![0.1; 8],
                inv_sqrt: (1..=8).map(|i| 1.0 / (i as f64).sqrt()).collect(),
            },
            NativeTaskSpec::BinaryLogReg {
                task_id: "t_blr".into(),
                n_samples: 4,
                dim_w: 8,
                steps: 4,
                init_x: vec![0.1; 9],
                x_mat: vec![0.25; 4 * 8],
                y_vec: vec![0.0, 1.0, 0.0, 1.0],
            },
            NativeTaskSpec::HuberSparse {
                task_id: "t_hs".into(),
                n_samples: 4,
                dim: 8,
                steps: 4,
                init_x: vec![0.2; 8],
                x_mat: vec![0.3; 4 * 8],
                y_vec: vec![1.0; 4],
                delta: 1.0,
            },
            NativeTaskSpec::Softmax4Class {
                task_id: "t_sm".into(),
                n_samples: 4,
                dim_in: 4,
                n_cls: 4,
                steps: 4,
                init_x: vec![0.05; 20],
                x_mat: vec![0.2; 16],
                y_idx: vec![0, 1, 2, 3],
            },
            NativeTaskSpec::MatrixFactorization {
                task_id: "t_mf".into(),
                m_rows: 4,
                rank: 2,
                steps: 4,
                init_x: vec![0.2; 16],
                m_target: vec![0.1; 16],
            },
            NativeTaskSpec::SklearnMlp2Layer {
                task_id: "t_mlp".into(),
                d_in: 4,
                hidden: 3,
                n_out: 3,
                is_reg: false,
                batch_size: 2,
                n_train: 4,
                n_test: 2,
                steps: 3,
                init_x: vec![0.05; 4 * 3 + 3 + 3 * 3 + 3],
                x_train: vec![0.1; 16],
                y_train_reg: vec![],
                y_train_cls: vec![0, 1, 2, 0],
                x_test: vec![0.2; 8],
                y_test_reg: vec![],
                y_test_cls: vec![0, 1],
                batch_indices: vec![0, 1, 2, 3, 0, 2, 1, 3],
            },
        ];

        for task in &tasks {
            let out_scalar = rollout_single_task(&prog, task, 0.01, None, false).unwrap();
            let out_simd = rollout_single_task(&prog, task, 0.01, None, true).unwrap();
            assert!(
                (out_scalar.score - out_simd.score).abs() < 1e-12,
                "score parity failed for {}",
                task.task_id()
            );
            assert!(
                (out_scalar.final_loss - out_simd.final_loss).abs() < 1e-12,
                "loss parity failed for {}",
                task.task_id()
            );
        }

        let res_suite_scalar =
            evaluate_program_suite(&prog, &tasks, &[0.005, 0.01], None, false).unwrap();
        let res_suite_simd =
            evaluate_program_suite(&prog, &tasks, &[0.005, 0.01], None, true).unwrap();
        assert!((res_suite_scalar.fitness - res_suite_simd.fitness).abs() < 1e-12);
    }
}
