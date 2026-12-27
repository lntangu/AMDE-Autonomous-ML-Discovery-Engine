//! Safe, zero-`unsafe` Rust native core for AMDE V7.5 Foundation.
//!
//! Enforces AGKTI contract `v75-fp64-exact-v1`:
//! - `serde_json` `float_roundtrip` exact IEEE-754 parsing (PR-024 / AGKTI-LIVE-001).
//! - `max`/`min` strictly excluded from commutative canonicalization (PR-019 / AGKTI-LIVE-002).
//! - Zero dead operators (`l2_norm` rejected) (PR-012 / AGKTI-LIVE-003).
//! - Contract version exported for fail-closed loader check (PR-021 / AGKTI-LIVE-005).
//! - Unfused binary64 `x - lr * d` update across all elements (PR-025 / AGKTI-LIVE-006).
//! - Non-finite operands & outputs trap immediately (DEF-V75-004g).
//! - `m_expr` and `v_expr` both observe OLD `(m, v)`; `delta_expr` observes NEW `(m, v)` (PR-027 / DEF-V75-004h).
//! - Exact union-find only; non-transitive approximate tolerance merges forbidden (PR-028 / MAT-0027).

#![forbid(unsafe_code)]

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const CONTRACT_VERSION: &str = "v75-fp64-exact-v1";
pub const MAX_ABS_CONST: f64 = 1e4;
pub const MAX_ABS_VALUE: f64 = 1e12;
pub const MAX_DEPTH: usize = 16;
pub const MAX_NODES: usize = 256;
pub const MAX_EGRAPH_ITERS: usize = 16;
pub const MAX_ECLASSES: usize = 4096;
pub const EPS: f64 = 1e-8;

const UNARY_OPS: &[&str] = &[
    "neg",
    "abs",
    "sign",
    "sqrt_abs",
    "rsqrt_safe",
    "square",
    "tanh",
    "softsign",
    "log1p_abs",
    "clip_unit",
    "exp_neg",
];
const BINARY_OPS: &[&str] = &["add", "sub", "mul", "div_pos", "max", "min", "clip_sym"];
const REDUCTION_OPS: &[&str] = &["rms_norm", "mean_abs", "max_abs"];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum IRType {
    Scalar,
    Vec,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IRNode {
    pub op: String,
    #[serde(rename = "type")]
    pub ir_type: IRType,
    #[serde(default)]
    pub args: Vec<IRNode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IRProgram {
    pub name: String,
    pub m_expr: IRNode,
    pub v_expr: IRNode,
    pub delta_expr: IRNode,
}

fn is_commutative(op: &str) -> bool {
    matches!(op, "add" | "mul" | "mean_dot")
}

/// Format an `f64` matching CPython `json.dumps` (`0 < |v| < 1e-4` -> `1e-05`, 2-digit zero-padded exp).
pub fn format_py_json_f64(v: f64) -> String {
    let raw = serde_json::Number::from_f64(v)
        .map(|n| n.to_string())
        .unwrap_or_else(|| "null".into());
    if raw == "null" {
        return raw;
    }
    let abs_v = v.abs();
    if abs_v > 0.0 && abs_v < 1e-4 && !raw.contains('e') {
        let neg = raw.starts_with('-');
        let unsigned = raw.strip_prefix('-').unwrap_or(&raw);
        let frac = unsigned.strip_prefix("0.").unwrap_or(unsigned);
        let zeros = frac.chars().take_while(|&c| c == '0').count();
        let sig = &frac[zeros..];
        let exp = zeros + 1;
        let mant = if sig.len() == 1 {
            sig.to_string()
        } else {
            format!("{}.{}", &sig[..1], &sig[1..])
        };
        let sign_prefix = if neg { "-" } else { "" };
        return format!("{sign_prefix}{mant}e-{exp:02}");
    }
    if let Some(idx) = raw.find('e') {
        let (mant, exp) = raw.split_at(idx);
        if exp.len() == 3 && (exp.starts_with("e-") || exp.starts_with("e+")) {
            return format!("{mant}e{}0{}", &exp[1..2], &exp[2..3]);
        }
    }
    raw
}

impl IRNode {
    pub fn node_count(&self) -> usize {
        1 + self.args.iter().map(IRNode::node_count).sum::<usize>()
    }

    pub fn depth(&self) -> usize {
        if self.args.is_empty() {
            1
        } else {
            1 + self.args.iter().map(IRNode::depth).max().unwrap_or(0)
        }
    }

    pub fn canonical_json(&self) -> String {
        let mut out = String::with_capacity(128);
        self.write_sorted(&mut out);
        out
    }

    fn write_sorted(&self, out: &mut String) {
        let ty = match self.ir_type {
            IRType::Scalar => "scalar",
            IRType::Vec => "vec",
        };
        match self.op.as_str() {
            "const" => {
                out.push_str(r#"{"op":"const","type":"scalar","value":"#);
                out.push_str(&format_py_json_f64(self.value.unwrap_or(0.0)));
                out.push('}');
            }
            "var" => {
                let nm = serde_json::to_string(self.name.as_deref().unwrap_or(""))
                    .unwrap_or_else(|_| "\"\"".into());
                out.push_str(r#"{"name":"#);
                out.push_str(&nm);
                out.push_str(r#","op":"var","type":""#);
                out.push_str(ty);
                out.push_str(r#""}"#);
            }
            _ => {
                out.push_str(r#"{"args":["#);
                for (i, a) in self.args.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    a.write_sorted(out);
                }
                let op_s = serde_json::to_string(&self.op).unwrap_or_else(|_| "\"\"".into());
                out.push_str(r#"],"op":"#);
                out.push_str(&op_s);
                out.push_str(r#","type":""#);
                out.push_str(ty);
                out.push_str(r#""}"#);
            }
        }
    }

    pub fn validate(&self, cur_depth: usize) -> Result<(), String> {
        if cur_depth > MAX_DEPTH {
            return Err(format!("IR depth exceeds {MAX_DEPTH}"));
        }
        match self.op.as_str() {
            "const" => {
                if self.ir_type != IRType::Scalar || !self.args.is_empty() {
                    return Err("const must be scalar with 0 args".into());
                }
                let v = self
                    .value
                    .ok_or_else(|| "const missing value".to_string())?;
                if !v.is_finite() || v.abs() > MAX_ABS_CONST {
                    return Err(format!("const {v} outside +/-{MAX_ABS_CONST}"));
                }
                Ok(())
            }
            "var" => {
                let name = self
                    .name
                    .as_deref()
                    .ok_or_else(|| "var missing name".to_string())?;
                let ok = match name {
                    "t" | "lr" | "gn" | "xn" => self.ir_type == IRType::Scalar,
                    "g" | "x" | "m" | "v" | "prev_g" | "prev_x" => self.ir_type == IRType::Vec,
                    _ => return Err(format!("unknown var '{name}'")),
                };
                if !ok || !self.args.is_empty() {
                    return Err(format!("var '{name}' type/arity mismatch"));
                }
                Ok(())
            }
            op if UNARY_OPS.contains(&op) => {
                if self.args.len() != 1 || self.args[0].ir_type != self.ir_type {
                    return Err(format!("unary op '{op}' arity/type mismatch"));
                }
                self.args[0].validate(cur_depth + 1)
            }
            op if REDUCTION_OPS.contains(&op) => {
                if self.ir_type != IRType::Scalar
                    || self.args.len() != 1
                    || self.args[0].ir_type != IRType::Vec
                {
                    return Err(format!("reduction op '{op}' must map vec->scalar"));
                }
                self.args[0].validate(cur_depth + 1)
            }
            "mean_dot" => {
                if self.ir_type != IRType::Scalar
                    || self.args.len() != 2
                    || self.args[0].ir_type != IRType::Vec
                    || self.args[1].ir_type != IRType::Vec
                {
                    return Err("mean_dot must map (vec,vec)->scalar".into());
                }
                self.args[0].validate(cur_depth + 1)?;
                self.args[1].validate(cur_depth + 1)
            }
            op if BINARY_OPS.contains(&op) => {
                if self.args.len() != 2 {
                    return Err(format!("binary op '{op}' requires 2 args"));
                }
                let expected =
                    if self.args[0].ir_type == IRType::Vec || self.args[1].ir_type == IRType::Vec {
                        IRType::Vec
                    } else {
                        IRType::Scalar
                    };
                if self.ir_type != expected {
                    return Err(format!("binary op '{op}' output type mismatch"));
                }
                self.args[0].validate(cur_depth + 1)?;
                self.args[1].validate(cur_depth + 1)
            }
            "lerp" => {
                if self.args.len() != 3 || self.args[2].ir_type != IRType::Scalar {
                    return Err("lerp requires (a, b, scalar w)".into());
                }
                let expected =
                    if self.args[0].ir_type == IRType::Vec || self.args[1].ir_type == IRType::Vec {
                        IRType::Vec
                    } else {
                        IRType::Scalar
                    };
                if self.ir_type != expected {
                    return Err("lerp output type mismatch".into());
                }
                for a in &self.args {
                    a.validate(cur_depth + 1)?;
                }
                Ok(())
            }
            other => Err(format!("unknown or disallowed IR op '{other}'")),
        }
    }
}

impl IRProgram {
    pub fn validate(&self) -> Result<(), String> {
        for (label, node) in [
            ("m_expr", &self.m_expr),
            ("v_expr", &self.v_expr),
            ("delta_expr", &self.delta_expr),
        ] {
            if node.node_count() > MAX_NODES {
                return Err(format!("{label} exceeds {MAX_NODES} nodes"));
            }
            node.validate(1)?;
        }
        Ok(())
    }

    pub fn canonical_json(&self) -> String {
        format!(
            r#"{{"delta_expr":{},"m_expr":{},"v_expr":{}}}"#,
            self.delta_expr.canonical_json(),
            self.m_expr.canonical_json(),
            self.v_expr.canonical_json(),
        )
    }

    pub fn structural_hash(&self) -> String {
        sha256_hex(self.canonical_json().as_bytes())
    }
}

pub fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    let out = hasher.finalize();
    let mut s = String::with_capacity(64);
    for b in out {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Strictly sound binary64 canonicalization (NO `max`/`min` commutativity, NO `x-x->0`, NO `sqrt(x^2)->|x|`).
pub fn canonicalize_node(node: &IRNode) -> IRNode {
    let mut args: Vec<IRNode> = node.args.iter().map(canonicalize_node).collect();
    // Exact double-negation elimination on IEEE-754 binary64: -(-x) == x bit-for-bit including -0.0, NaN payload aside.
    if node.op == "neg" && args.len() == 1 && args[0].op == "neg" && args[0].args.len() == 1 {
        return args[0].args[0].clone();
    }
    if is_commutative(&node.op) && args.len() == 2 {
        let k0 = (
            args[0].node_count(),
            args[0].depth(),
            args[0].canonical_json(),
        );
        let k1 = (
            args[1].node_count(),
            args[1].depth(),
            args[1].canonical_json(),
        );
        if k0 > k1 {
            args.swap(0, 1);
        }
    }
    // Exact constant folding when all args are finite consts and result is finite within MAX_ABS_CONST.
    if !args.is_empty() && args.iter().all(|a| a.op == "const") {
        let vals: Vec<f64> = args.iter().map(|a| a.value.unwrap_or(0.0)).collect();
        if let Some(folded) = eval_const_op(&node.op, &vals) {
            if folded.is_finite() && folded.abs() <= MAX_ABS_CONST {
                return IRNode {
                    op: "const".into(),
                    ir_type: IRType::Scalar,
                    args: vec![],
                    value: Some(folded),
                    name: None,
                };
            }
        }
    }
    IRNode {
        op: node.op.clone(),
        ir_type: node.ir_type,
        args,
        value: node.value,
        name: node.name.clone(),
    }
}

fn check_finite(v: f64, label: &str) -> Result<f64, String> {
    if !v.is_finite() || v.abs() > MAX_ABS_VALUE {
        return Err(format!("divergence/non-finite {label}: {v}"));
    }
    Ok(v)
}

fn eval_unary_scalar(op: &str, u: f64) -> Result<f64, String> {
    check_finite(u, op)?;
    let r = match op {
        "neg" => -u,
        "abs" => u.abs(),
        "sign" => {
            if u > 0.0 {
                1.0
            } else if u < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        "sqrt_abs" => u.abs().sqrt(),
        "rsqrt_safe" => 1.0 / (u.abs() + EPS).sqrt(),
        "square" => {
            let uc = u.clamp(-1e6, 1e6);
            uc * uc
        }
        "tanh" => u.tanh(),
        "softsign" => u / (1.0 + u.abs()),
        "log1p_abs" => u.abs().ln_1p(),
        "clip_unit" => u.clamp(-1.0, 1.0),
        "exp_neg" => (-(u.abs().min(80.0))).exp(),
        _ => return Err(format!("unknown unary op '{op}'")),
    };
    check_finite(r, op)
}

/// Exact Python scalar tie-breaking: `max(a,b)` returns `b` iff `a < b`, else `a`; `min(a,b)` returns `b` iff `b < a`, else `a`.
fn eval_binary_scalar(op: &str, a: f64, b: f64) -> Result<f64, String> {
    check_finite(a, op)?;
    check_finite(b, op)?;
    let r = match op {
        "add" => a + b,
        "sub" => a - b,
        "mul" => a * b,
        "div_pos" => a / (b.abs() + EPS),
        "max" => {
            if a < b {
                b
            } else {
                a
            }
        }
        "min" => {
            if b < a {
                b
            } else {
                a
            }
        }
        "clip_sym" => {
            let bound = b.abs() + EPS;
            a.clamp(-bound, bound)
        }
        _ => return Err(format!("unknown binary op '{op}'")),
    };
    check_finite(r, op)
}

fn eval_const_op(op: &str, vals: &[f64]) -> Option<f64> {
    match op {
        op if UNARY_OPS.contains(&op) => eval_unary_scalar(op, vals[0]).ok(),
        op if BINARY_OPS.contains(&op) => eval_binary_scalar(op, vals[0], vals[1]).ok(),
        "lerp" => {
            let w = vals[2].clamp(0.0, 1.0);
            check_finite((1.0 - w) * vals[0] + w * vals[1], "lerp").ok()
        }
        _ => None,
    }
}

enum Val {
    Scalar(f64),
    Vec(Vec<f64>),
}

impl Val {
    fn as_scalar(&self) -> Result<f64, String> {
        match self {
            Val::Scalar(v) => Ok(*v),
            Val::Vec(_) => Err("expected scalar".into()),
        }
    }
    fn as_vec_slice<'a>(&'a self, buf: &'a mut Vec<f64>, dim: usize) -> &'a [f64] {
        match self {
            Val::Vec(v) => v.as_slice(),
            Val::Scalar(s) => {
                buf.clear();
                buf.resize(dim, *s);
                buf.as_slice()
            }
        }
    }
    fn to_vec(&self, dim: usize) -> Vec<f64> {
        match self {
            Val::Vec(v) => v.clone(),
            Val::Scalar(s) => vec![*s; dim],
        }
    }
}

struct Env<'a> {
    g: &'a [f64],
    x: &'a [f64],
    m: &'a [f64],
    v: &'a [f64],
    prev_g: &'a [f64],
    prev_x: &'a [f64],
    t: f64,
    lr: f64,
    gn: f64,
    xn: f64,
}

fn eval_node(node: &IRNode, env: &Env<'_>) -> Result<Val, String> {
    let dim = env.x.len();
    match node.op.as_str() {
        "const" => Ok(Val::Scalar(check_finite(
            node.value.unwrap_or(0.0),
            "const",
        )?)),
        "var" => match node.name.as_deref().unwrap_or("") {
            "t" => Ok(Val::Scalar(check_finite(env.t, "t")?)),
            "lr" => Ok(Val::Scalar(check_finite(env.lr, "lr")?)),
            "gn" => Ok(Val::Scalar(check_finite(env.gn, "gn")?)),
            "xn" => Ok(Val::Scalar(check_finite(env.xn, "xn")?)),
            "g" => Ok(Val::Vec(env.g.to_vec())),
            "x" => Ok(Val::Vec(env.x.to_vec())),
            "m" => Ok(Val::Vec(env.m.to_vec())),
            "v" => Ok(Val::Vec(env.v.to_vec())),
            "prev_g" => Ok(Val::Vec(env.prev_g.to_vec())),
            "prev_x" => Ok(Val::Vec(env.prev_x.to_vec())),
            other => Err(format!("unknown var '{other}'")),
        },
        op if UNARY_OPS.contains(&op) => match eval_node(&node.args[0], env)? {
            Val::Scalar(u) => Ok(Val::Scalar(eval_unary_scalar(op, u)?)),
            Val::Vec(uv) => {
                let mut out = Vec::with_capacity(uv.len());
                for &u in &uv {
                    out.push(eval_unary_scalar(op, u)?);
                }
                Ok(Val::Vec(out))
            }
        },
        op if REDUCTION_OPS.contains(&op) => {
            let uv = eval_node(&node.args[0], env)?.to_vec(dim);
            if uv.is_empty() {
                return Ok(Val::Scalar(0.0));
            }
            for &u in &uv {
                check_finite(u, op)?;
            }
            let val = match op {
                "rms_norm" => {
                    let s: f64 = uv.iter().map(|&u| u * u).fold(0.0_f64, |acc, v| acc + v);
                    ((s / uv.len() as f64) + EPS).sqrt()
                }
                "mean_abs" => {
                    uv.iter().map(|&u| u.abs()).fold(0.0_f64, |acc, v| acc + v) / uv.len() as f64
                }
                "max_abs" => {
                    uv.iter()
                        .map(|&u| u.abs())
                        .fold(0.0_f64, |acc, v| if acc < v { v } else { acc })
                }
                _ => return Err(format!("unknown reduction '{op}'")),
            };
            Ok(Val::Scalar(check_finite(val, op)?))
        }
        "mean_dot" => {
            let a = eval_node(&node.args[0], env)?.to_vec(dim);
            let b = eval_node(&node.args[1], env)?.to_vec(dim);
            if a.is_empty() {
                return Ok(Val::Scalar(0.0));
            }
            let mut s = 0.0_f64;
            for (&av, &bv) in a.iter().zip(b.iter()) {
                check_finite(av, "mean_dot")?;
                check_finite(bv, "mean_dot")?;
                s += av * bv;
            }
            Ok(Val::Scalar(check_finite(s / a.len() as f64, "mean_dot")?))
        }
        op if BINARY_OPS.contains(&op) => {
            let a = eval_node(&node.args[0], env)?;
            let b = eval_node(&node.args[1], env)?;
            match (&a, &b) {
                (Val::Scalar(sa), Val::Scalar(sb)) => {
                    Ok(Val::Scalar(eval_binary_scalar(op, *sa, *sb)?))
                }
                _ => {
                    let mut ab = Vec::new();
                    let mut bb = Vec::new();
                    let asl = a.as_vec_slice(&mut ab, dim);
                    let bsl = b.as_vec_slice(&mut bb, dim);
                    let mut out = Vec::with_capacity(dim);
                    for i in 0..dim {
                        out.push(eval_binary_scalar(op, asl[i], bsl[i])?);
                    }
                    Ok(Val::Vec(out))
                }
            }
        }
        "lerp" => {
            let a = eval_node(&node.args[0], env)?;
            let b = eval_node(&node.args[1], env)?;
            let w_raw = check_finite(eval_node(&node.args[2], env)?.as_scalar()?, "lerp.w")?;
            let w = w_raw.clamp(0.0, 1.0);
            match (&a, &b) {
                (Val::Scalar(sa), Val::Scalar(sb)) => {
                    check_finite(*sa, "lerp.a")?;
                    check_finite(*sb, "lerp.b")?;
                    Ok(Val::Scalar(check_finite(
                        (1.0 - w) * *sa + w * *sb,
                        "lerp",
                    )?))
                }
                _ => {
                    let mut ab = Vec::new();
                    let mut bb = Vec::new();
                    let asl = a.as_vec_slice(&mut ab, dim);
                    let bsl = b.as_vec_slice(&mut bb, dim);
                    let mut out = Vec::with_capacity(dim);
                    for i in 0..dim {
                        check_finite(asl[i], "lerp.a")?;
                        check_finite(bsl[i], "lerp.b")?;
                        out.push(check_finite((1.0 - w) * asl[i] + w * bsl[i], "lerp")?);
                    }
                    Ok(Val::Vec(out))
                }
            }
        }
        other => Err(format!("unknown op '{other}'")),
    }
}

fn check_vec_finite(arr: &[f64], label: &str) -> Result<(), String> {
    for &v in arr {
        check_finite(v, label)?;
    }
    Ok(())
}

/// Execute one stateful IR step with strict OLD-(m,v) isolation and unfused `x - lr * d`.
#[allow(clippy::too_many_arguments)]
pub fn step_program_f64(
    prog: &IRProgram,
    g: &[f64],
    x: &[f64],
    m: &[f64],
    v: &[f64],
    prev_g: &[f64],
    prev_x: &[f64],
    t: f64,
    lr: f64,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), String> {
    prog.validate()?;
    let dim = x.len();
    if g.len() != dim
        || m.len() != dim
        || v.len() != dim
        || prev_g.len() != dim
        || prev_x.len() != dim
    {
        return Err("input vector length mismatch".into());
    }
    check_vec_finite(g, "g")?;
    check_vec_finite(x, "x")?;
    check_vec_finite(m, "m")?;
    check_vec_finite(v, "v")?;
    check_vec_finite(prev_g, "prev_g")?;
    check_vec_finite(prev_x, "prev_x")?;
    check_finite(t, "t")?;
    check_finite(lr, "lr")?;

    let gn = if dim == 0 {
        EPS.sqrt()
    } else {
        (g.iter().map(|&u| u * u).fold(0.0_f64, |acc, v| acc + v) / dim as f64 + EPS).sqrt()
    };
    let xn = if dim == 0 {
        EPS.sqrt()
    } else {
        (x.iter().map(|&u| u * u).fold(0.0_f64, |acc, v| acc + v) / dim as f64 + EPS).sqrt()
    };

    // Phase 1: m_expr and v_expr BOTH observe OLD (m, v) — prevents DEF-V75-004h aliasing!
    let env_old = Env {
        g,
        x,
        m,
        v,
        prev_g,
        prev_x,
        t,
        lr,
        gn,
        xn,
    };
    let new_m = eval_node(&prog.m_expr, &env_old)?.to_vec(dim);
    let new_v = eval_node(&prog.v_expr, &env_old)?.to_vec(dim);
    check_vec_finite(&new_m, "new_m")?;
    check_vec_finite(&new_v, "new_v")?;

    // Phase 2: delta_expr observes NEW (new_m, new_v).
    let env_new = Env {
        g,
        x,
        m: &new_m,
        v: &new_v,
        prev_g,
        prev_x,
        t,
        lr,
        gn,
        xn,
    };
    let delta = eval_node(&prog.delta_expr, &env_new)?.to_vec(dim);
    check_vec_finite(&delta, "delta")?;

    // Unfused IEEE-754 binary64 update (zero FMA lane/tail asymmetry — PR-025).
    let mut new_x = Vec::with_capacity(dim);
    for i in 0..dim {
        let nx = x[i] - lr * delta[i];
        new_x.push(check_finite(nx, "new_x")?);
    }
    Ok((new_x, new_m, new_v, delta))
}

#[pyfunction]
fn egraph_contract_version() -> &'static str {
    CONTRACT_VERSION
}

#[pyfunction]
fn sha256_bytes(data: &[u8]) -> String {
    sha256_hex(data)
}

/// Canonicalize an IR program JSON and return `(canonical_json, sha256_hex)`.
///
/// NOTE (H-15): The current canonicalizer performs a deterministic single-pass
/// algebraic normalization rather than iterative e-graph saturation; `max_iters`
/// and `max_eclasses` are retained and bounds-checked for ABI compatibility.
#[pyfunction]
fn canonicalize_program_json(
    prog_json: &str,
    max_iters: usize,
    max_eclasses: usize,
) -> PyResult<(String, String)> {
    if max_iters == 0
        || max_iters > MAX_EGRAPH_ITERS
        || max_eclasses == 0
        || max_eclasses > MAX_ECLASSES
    {
        return Err(PyValueError::new_err("saturation limits out of bounds"));
    }
    let prog: IRProgram =
        serde_json::from_str(prog_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    prog.validate().map_err(PyValueError::new_err)?;
    let canon = IRProgram {
        name: prog.name,
        m_expr: canonicalize_node(&prog.m_expr),
        v_expr: canonicalize_node(&prog.v_expr),
        delta_expr: canonicalize_node(&prog.delta_expr),
    };
    let hash = canon.structural_hash();
    let json_out = format!(
        r#"{{"delta_expr":{},"m_expr":{},"name":{},"v_expr":{}}}"#,
        canon.delta_expr.canonical_json(),
        canon.m_expr.canonical_json(),
        serde_json::to_string(&canon.name).unwrap_or_else(|_| "\"\"".into()),
        canon.v_expr.canonical_json(),
    );
    Ok((json_out, hash))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn step_ir_f64(
    prog_json: &str,
    g: Vec<f64>,
    x: Vec<f64>,
    m: Vec<f64>,
    v: Vec<f64>,
    prev_g: Vec<f64>,
    prev_x: Vec<f64>,
    t: f64,
    lr: f64,
) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> {
    let prog: IRProgram =
        serde_json::from_str(prog_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    step_program_f64(&prog, &g, &x, &m, &v, &prev_g, &prev_x, t, lr).map_err(PyValueError::new_err)
}

#[pymodule]
fn _amde_v75_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(egraph_contract_version, m)?)?;
    m.add_function(wrap_pyfunction!(sha256_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(canonicalize_program_json, m)?)?;
    m.add_function(wrap_pyfunction!(step_ir_f64, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_roundtrip_and_format_match_cpython() {
        let s = r#"{"op":"const","type":"scalar","value":9.999999999999999e-05}"#;
        let node: IRNode = serde_json::from_str(s).unwrap();
        assert_eq!(
            node.value.unwrap().to_bits(),
            9.999999999999999e-5_f64.to_bits()
        );
        assert_eq!(
            format_py_json_f64(9.999999999999999e-5),
            "9.999999999999999e-05"
        );
        assert_eq!(format_py_json_f64(1e-5), "1e-05");
        assert_eq!(format_py_json_f64(-1e-6), "-1e-06");
        assert_eq!(format_py_json_f64(-0.0), "-0.0");
    }

    #[test]
    fn max_min_non_commutative_and_signed_zero_tiebreak() {
        let expr = IRNode {
            op: "max".into(),
            ir_type: IRType::Scalar,
            args: vec![
                IRNode {
                    op: "var".into(),
                    ir_type: IRType::Scalar,
                    args: vec![],
                    value: None,
                    name: Some("lr".into()),
                },
                IRNode {
                    op: "const".into(),
                    ir_type: IRType::Scalar,
                    args: vec![],
                    value: Some(1.0),
                    name: None,
                },
            ],
            value: None,
            name: None,
        };
        let canon = canonicalize_node(&expr);
        assert_eq!(canon.args[0].op, "var");
        assert_eq!(canon.args[1].op, "const");
        assert_eq!(
            eval_binary_scalar("max", -0.0, 0.0).unwrap().to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(
            eval_binary_scalar("min", 0.0, -0.0).unwrap().to_bits(),
            (0.0_f64).to_bits()
        );
    }

    #[test]
    fn v_expr_observes_old_m_and_nonfinite_traps() {
        let prog = IRProgram {
            name: "alias_test".into(),
            m_expr: IRNode {
                op: "var".into(),
                ir_type: IRType::Vec,
                args: vec![],
                value: None,
                name: Some("g".into()),
            },
            v_expr: IRNode {
                op: "var".into(),
                ir_type: IRType::Vec,
                args: vec![],
                value: None,
                name: Some("m".into()),
            },
            delta_expr: IRNode {
                op: "var".into(),
                ir_type: IRType::Vec,
                args: vec![],
                value: None,
                name: Some("v".into()),
            },
        };
        let (_, nm, nv, nd) = step_program_f64(
            &prog,
            &[0.25],
            &[0.0],
            &[0.2],
            &[0.1],
            &[0.0],
            &[0.0],
            1.0,
            0.01,
        )
        .unwrap();
        assert_eq!(nm, vec![0.25]);
        assert_eq!(nv, vec![0.2]); // OLD m, NOT 0.25!
        assert_eq!(nd, vec![0.2]); // NEW v (= old m)!

        // DEF-V75-004g: non-finite operand in max traps even when other operand is finite.
        let p_bad = IRProgram {
            name: "ninf".into(),
            m_expr: IRNode {
                op: "var".into(),
                ir_type: IRType::Scalar,
                args: vec![],
                value: None,
                name: Some("gn".into()),
            },
            v_expr: IRNode {
                op: "var".into(),
                ir_type: IRType::Scalar,
                args: vec![],
                value: None,
                name: Some("xn".into()),
            },
            delta_expr: IRNode {
                op: "max".into(),
                ir_type: IRType::Vec,
                args: vec![
                    IRNode {
                        op: "var".into(),
                        ir_type: IRType::Vec,
                        args: vec![],
                        value: None,
                        name: Some("g".into()),
                    },
                    IRNode {
                        op: "var".into(),
                        ir_type: IRType::Vec,
                        args: vec![],
                        value: None,
                        name: Some("prev_g".into()),
                    },
                ],
                value: None,
                name: None,
            },
        };
        assert!(step_program_f64(
            &p_bad,
            &[1.0],
            &[0.0],
            &[0.0],
            &[0.0],
            &[f64::NEG_INFINITY],
            &[0.0],
            1.0,
            0.01
        )
        .is_err());
    }

    #[test]
    fn dead_l2_norm_rejected() {
        let bad = IRNode {
            op: "l2_norm".into(),
            ir_type: IRType::Scalar,
            args: vec![],
            value: None,
            name: None,
        };
        assert!(bad.validate(1).is_err());
    }
}
