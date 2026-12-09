//! AMDE 7.0 Flat Union-Find E-Graph Canonicalizer & SHA-256 Structural Hasher.
//!
//! Mirrors the rewrite semantics and canonical lexicographic typed extraction
//! of `amde.v6.egraph` without Python dict/itertools allocation overhead.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};

pub const EPS: f64 = 1e-8;
pub const MAX_ABS_CONST: f64 = 1e4;
pub const MAX_ABS_VALUE: f64 = 1e12;
pub const MAX_NODES_PER_EXPR: usize = 32;
pub const MAX_DEPTH: usize = 9;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum IRType {
    Scalar,
    Vec,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IRNodeJson {
    pub op: String,
    #[serde(rename = "type")]
    pub ir_type: IRType,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<IRNodeJson>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl IRNodeJson {
    pub fn node_count(&self) -> usize {
        1 + self.args.iter().map(IRNodeJson::node_count).sum::<usize>()
    }

    pub fn depth(&self) -> usize {
        if self.args.is_empty() {
            1
        } else {
            1 + self.args.iter().map(IRNodeJson::depth).max().unwrap_or(0)
        }
    }

    /// Match Python `json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))`
    pub fn canonical_json(&self) -> String {
        fn to_sorted_val(n: &IRNodeJson) -> serde_json::Value {
            let mut map = serde_json::Map::new();
            if n.op == "const" {
                let mut v = n.value.unwrap_or(0.0);
                if v == 0.0 {
                    v = 0.0;
                }
                map.insert("op".into(), serde_json::Value::String("const".into()));
                map.insert("type".into(), serde_json::Value::String("scalar".into()));
                map.insert(
                    "value".into(),
                    serde_json::Number::from_f64(v)
                        .map(serde_json::Value::Number)
                        .unwrap_or(serde_json::Value::Null),
                );
            } else if n.op == "var" {
                map.insert("name".into(), serde_json::Value::String(n.name.clone().unwrap_or_default()));
                map.insert("op".into(), serde_json::Value::String("var".into()));
                map.insert(
                    "type".into(),
                    serde_json::Value::String(match n.ir_type {
                        IRType::Scalar => "scalar".into(),
                        IRType::Vec => "vec".into(),
                    }),
                );
            } else {
                let args: Vec<serde_json::Value> = n.args.iter().map(to_sorted_val).collect();
                map.insert("args".into(), serde_json::Value::Array(args));
                map.insert("op".into(), serde_json::Value::String(n.op.clone()));
                map.insert(
                    "type".into(),
                    serde_json::Value::String(match n.ir_type {
                        IRType::Scalar => "scalar".into(),
                        IRType::Vec => "vec".into(),
                    }),
                );
            }
            serde_json::Value::Object(map)
        }
        serde_json::to_string(&to_sorted_val(self)).unwrap_or_default()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AlgIRProgramJson {
    #[serde(default = "default_name")]
    pub name: String,
    pub m_expr: IRNodeJson,
    pub v_expr: IRNodeJson,
    pub delta_expr: IRNodeJson,
}

fn default_name() -> String {
    "candidate".to_string()
}

fn is_commutative(op: &str) -> bool {
    matches!(op, "add" | "mul" | "max" | "min" | "mean_dot")
}

fn is_reduction_unary(op: &str) -> bool {
    matches!(op, "rms_norm" | "mean_abs" | "max_abs")
}

fn infer_op_type(op: &str, arg_types: &[IRType]) -> Option<IRType> {
    match op {
        "neg" | "abs" | "sign" | "sqrt_abs" | "rsqrt_safe" | "square" | "tanh" | "softsign"
        | "log1p_abs" | "clip_unit" | "exp_neg" => arg_types.first().copied(),
        "rms_norm" | "mean_abs" | "max_abs" => {
            if arg_types.len() == 1 && arg_types[0] == IRType::Vec {
                Some(IRType::Scalar)
            } else {
                None
            }
        }
        "mean_dot" => {
            if arg_types.len() == 2 && arg_types[0] == IRType::Vec && arg_types[1] == IRType::Vec {
                Some(IRType::Scalar)
            } else {
                None
            }
        }
        "add" | "sub" | "mul" | "div_pos" | "max" | "min" | "clip_sym" => {
            if arg_types.len() == 2 {
                if arg_types.contains(&IRType::Vec) {
                    Some(IRType::Vec)
                } else {
                    Some(IRType::Scalar)
                }
            } else {
                None
            }
        }
        "lerp" => {
            if arg_types.len() == 3 && arg_types[2] == IRType::Scalar {
                if arg_types[0] == IRType::Vec || arg_types[1] == IRType::Vec {
                    Some(IRType::Vec)
                } else {
                    Some(IRType::Scalar)
                }
            } else {
                None
            }
        }
        _ => None,
    }
}

fn eval_const_op(op: &str, vals: &[f64]) -> Option<f64> {
    let r = match op {
        "neg" => -vals[0],
        "abs" => vals[0].abs(),
        "sign" => {
            if vals[0] > 0.0 {
                1.0
            } else if vals[0] < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        "sqrt_abs" => vals[0].abs().sqrt(),
        "rsqrt_safe" => 1.0 / (vals[0].abs() + EPS).sqrt(),
        "square" => {
            let uc = vals[0].clamp(-1e6, 1e6);
            uc * uc
        }
        "tanh" => vals[0].tanh(),
        "softsign" => vals[0] / (1.0 + vals[0].abs()),
        "log1p_abs" => vals[0].abs().ln_1p(),
        "clip_unit" => vals[0].clamp(-1.0, 1.0),
        "exp_neg" => (-(vals[0].abs().min(80.0))).exp(),
        "add" => vals[0] + vals[1],
        "sub" => vals[0] - vals[1],
        "mul" => vals[0] * vals[1],
        "div_pos" => vals[0] / (vals[1].abs() + EPS),
        "max" => vals[0].max(vals[1]),
        "min" => vals[0].min(vals[1]),
        "clip_sym" => {
            let b = vals[1].abs() + EPS;
            vals[0].clamp(-b, b)
        }
        "lerp" => {
            let w = vals[2].clamp(0.0, 1.0);
            (1.0 - w) * vals[0] + w * vals[1]
        }
        _ => return None,
    };
    if r.is_finite() && r.abs() <= MAX_ABS_VALUE {
        Some(r)
    } else {
        None
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ENodeKey {
    op: String,
    ir_type: IRType,
    children: Vec<usize>,
    /// Quantized bit pattern for normalized constant f64 equality
    val_bits: Option<u64>,
    name: Option<String>,
}

impl ENodeKey {
    fn const_key(val: f64) -> Self {
        let mut r = (val * 1e12).round() / 1e12;
        if r == 0.0 {
            r = 0.0;
        }
        Self {
            op: "const".into(),
            ir_type: IRType::Scalar,
            children: Vec::new(),
            val_bits: Some(r.to_bits()),
            name: None,
        }
    }

    fn const_val(&self) -> Option<f64> {
        if self.op == "const" {
            self.val_bits.map(f64::from_bits)
        } else {
            None
        }
    }
}

pub struct EGraph {
    max_eclasses: usize,
    parent: Vec<usize>,
    eclasses: BTreeMap<usize, Vec<ENodeKey>>,
    hashcons: HashMap<ENodeKey, usize>,
}

impl EGraph {
    pub fn new(max_eclasses: usize) -> Self {
        Self {
            max_eclasses,
            parent: Vec::new(),
            eclasses: BTreeMap::new(),
            hashcons: HashMap::new(),
        }
    }

    pub fn find(&mut self, mut eid: usize) -> usize {
        while self.parent[eid] != eid {
            self.parent[eid] = self.parent[self.parent[eid]];
            eid = self.parent[eid];
        }
        eid
    }

    fn canonical_enode(&mut self, en: &ENodeKey) -> ENodeKey {
        let mut children: Vec<usize> = en.children.iter().map(|&c| self.find(c)).collect();
        if is_commutative(&en.op) && children.len() == 2 && children[0] > children[1] {
            children.swap(0, 1);
        }
        ENodeKey {
            op: en.op.clone(),
            ir_type: en.ir_type,
            children,
            val_bits: en.val_bits,
            name: en.name.clone(),
        }
    }

    fn add_enode(&mut self, en: ENodeKey) -> usize {
        let canon = self.canonical_enode(&en);
        if let Some(&existing) = self.hashcons.get(&canon) {
            return self.find(existing);
        }
        let eid = self.parent.len();
        self.parent.push(eid);
        self.eclasses.insert(eid, vec![canon.clone()]);
        self.hashcons.insert(canon, eid);
        eid
    }

    fn merge(&mut self, id1: usize, id2: usize) -> usize {
        let mut r1 = self.find(id1);
        let mut r2 = self.find(id2);
        if r1 == r2 {
            return r1;
        }
        if r1 > r2 {
            std::mem::swap(&mut r1, &mut r2);
        }
        self.parent[r2] = r1;
        if let Some(moved) = self.eclasses.remove(&r2) {
            self.eclasses.entry(r1).or_default().extend(moved);
        }
        r1
    }

    pub fn add_ir(&mut self, node: &IRNodeJson) -> usize {
        if node.op == "const" {
            return self.add_enode(ENodeKey::const_key(node.value.unwrap_or(0.0)));
        }
        if node.op == "var" {
            return self.add_enode(ENodeKey {
                op: "var".into(),
                ir_type: node.ir_type,
                children: Vec::new(),
                val_bits: None,
                name: node.name.clone(),
            });
        }
        let children: Vec<usize> = node.args.iter().map(|a| self.add_ir(a)).collect();
        self.add_enode(ENodeKey {
            op: node.op.clone(),
            ir_type: node.ir_type,
            children,
            val_bits: None,
            name: None,
        })
    }

    fn rebuild(&mut self) {
        let mut changed = true;
        while changed {
            changed = false;
            let mut new_hc: HashMap<ENodeKey, usize> = HashMap::new();
            let mut merges: Vec<(usize, usize)> = Vec::new();
            let keys: Vec<usize> = self.eclasses.keys().copied().collect();
            for root in keys {
                let real_root = self.find(root);
                let nodes = self.eclasses.get(&root).cloned().unwrap_or_default();
                let mut deduped = Vec::new();
                let mut seen_local = HashSet::new();
                for n in nodes {
                    let cn = self.canonical_enode(&n);
                    if let Some(&ex) = new_hc.get(&cn) {
                        let ex_r = self.find(ex);
                        if ex_r != real_root {
                            merges.push((real_root, ex_r));
                            changed = true;
                        }
                    } else {
                        new_hc.insert(cn.clone(), real_root);
                    }
                    if seen_local.insert(cn.clone()) {
                        deduped.push(cn);
                    }
                }
                self.eclasses.insert(root, deduped);
            }
            self.hashcons = new_hc;
            for (a, b) in merges {
                self.merge(a, b);
            }
        }
    }

    fn const_val(&mut self, eid: usize) -> Option<f64> {
        let r = self.find(eid);
        if let Some(list) = self.eclasses.get(&r) {
            for en in list {
                if let Some(v) = en.const_val() {
                    return Some(v);
                }
            }
        }
        None
    }

    fn is_zero(&mut self, eid: usize) -> bool {
        self.const_val(eid).is_some_and(|v| v.abs() <= 1e-12)
    }

    fn is_one(&mut self, eid: usize) -> bool {
        self.const_val(eid).is_some_and(|v| (v - 1.0).abs() <= 1e-12)
    }

    fn is_neg_one(&mut self, eid: usize) -> bool {
        self.const_val(eid).is_some_and(|v| (v + 1.0).abs() <= 1e-12)
    }

    fn eclass_type(&mut self, eid: usize) -> IRType {
        let r = self.find(eid);
        self.eclasses
            .get(&r)
            .and_then(|v| v.first())
            .map(|e| e.ir_type)
            .unwrap_or(IRType::Scalar)
    }

    pub fn saturate(&mut self, max_iters: usize) {
        for _ in 0..max_iters {
            if self.eclasses.len() >= self.max_eclasses {
                break;
            }
            let mut merges: Vec<(usize, usize)> = Vec::new();
            let mut zero_eid: Option<usize> = None;
            let eids: Vec<usize> = self.eclasses.keys().copied().collect();

            for eid in eids {
                if self.eclasses.len() >= self.max_eclasses {
                    break;
                }
                let root = self.find(eid);
                let nodes = self.eclasses.get(&root).cloned().unwrap_or_default();
                for en in nodes {
                    if !en.children.is_empty() && en.ir_type == IRType::Scalar {
                        let cvals: Option<Vec<f64>> =
                            en.children.iter().map(|&c| self.const_val(c)).collect();
                        if let Some(vals) = cvals {
                            if let Some(folded) = eval_const_op(&en.op, &vals) {
                                if folded.abs() <= MAX_ABS_CONST {
                                    let f_eid = self.add_enode(ENodeKey::const_key(folded));
                                    merges.push((root, f_eid));
                                    continue;
                                }
                            }
                        }
                    }

                    if en.children.len() == 1 {
                        let c0 = self.find(en.children[0]);
                        let c0_nodes = self.eclasses.get(&c0).cloned().unwrap_or_default();
                        match en.op.as_str() {
                            "neg" => {
                                for inner in c0_nodes {
                                    if inner.op == "neg" {
                                        merges.push((root, inner.children[0]));
                                    }
                                }
                            }
                            "abs" => {
                                for inner in c0_nodes {
                                    if inner.op == "abs" || inner.op == "square" {
                                        merges.push((root, c0));
                                    } else if inner.op == "neg" {
                                        let nn = self.add_enode(ENodeKey {
                                            op: "abs".into(),
                                            ir_type: en.ir_type,
                                            children: vec![inner.children[0]],
                                            val_bits: None,
                                            name: None,
                                        });
                                        merges.push((root, nn));
                                    }
                                }
                            }
                            "sign" => {
                                for inner in c0_nodes {
                                    if inner.op == "sign" {
                                        merges.push((root, c0));
                                    }
                                }
                            }
                            "square" => {
                                for inner in c0_nodes {
                                    if inner.op == "neg" || inner.op == "abs" {
                                        let nn = self.add_enode(ENodeKey {
                                            op: "square".into(),
                                            ir_type: en.ir_type,
                                            children: vec![inner.children[0]],
                                            val_bits: None,
                                            name: None,
                                        });
                                        merges.push((root, nn));
                                    }
                                }
                            }
                            "sqrt_abs" => {
                                for inner in c0_nodes {
                                    if inner.op == "square" {
                                        let nn = self.add_enode(ENodeKey {
                                            op: "abs".into(),
                                            ir_type: en.ir_type,
                                            children: vec![inner.children[0]],
                                            val_bits: None,
                                            name: None,
                                        });
                                        merges.push((root, nn));
                                    }
                                }
                            }
                            "clip_unit" => {
                                for inner in c0_nodes {
                                    if matches!(inner.op.as_str(), "clip_unit" | "sign" | "tanh" | "softsign") {
                                        merges.push((root, c0));
                                    }
                                }
                            }
                            "mean_abs" | "max_abs" if self.is_zero(c0) => {
                                let z = *zero_eid.get_or_insert_with(|| self.add_enode(ENodeKey::const_key(0.0)));
                                merges.push((root, z));
                            }
                            _ => {}
                        }
                    } else if en.children.len() == 2 {
                        let a = self.find(en.children[0]);
                        let b = self.find(en.children[1]);
                        match en.op.as_str() {
                            "add" => {
                                if self.is_zero(b) {
                                    merges.push((root, a));
                                } else if self.is_zero(a) {
                                    merges.push((root, b));
                                } else if a == b && en.ir_type == IRType::Scalar {
                                    let two = self.add_enode(ENodeKey::const_key(2.0));
                                    let m = self.add_enode(ENodeKey {
                                        op: "mul".into(),
                                        ir_type: en.ir_type,
                                        children: vec![two, a],
                                        val_bits: None,
                                        name: None,
                                    });
                                    merges.push((root, m));
                                } else {
                                    let nb_list = self.eclasses.get(&b).cloned().unwrap_or_default();
                                    for nb in nb_list {
                                        if nb.op == "neg" && self.find(nb.children[0]) == a {
                                            let z = *zero_eid.get_or_insert_with(|| self.add_enode(ENodeKey::const_key(0.0)));
                                            merges.push((root, z));
                                        }
                                    }
                                    let na_list = self.eclasses.get(&a).cloned().unwrap_or_default();
                                    for na in na_list {
                                        if na.op == "neg" && self.find(na.children[0]) == b {
                                            let z = *zero_eid.get_or_insert_with(|| self.add_enode(ENodeKey::const_key(0.0)));
                                            merges.push((root, z));
                                        }
                                        if na.op == "add" && self.eclasses.len() < self.max_eclasses {
                                            let x_id = self.find(na.children[0]);
                                            let y_id = self.find(na.children[1]);
                                            let yt = self.eclass_type(y_id);
                                            let bt = self.eclass_type(b);
                                            let ybt = if yt == IRType::Vec || bt == IRType::Vec {
                                                IRType::Vec
                                            } else {
                                                IRType::Scalar
                                            };
                                            let yb = self.add_enode(ENodeKey {
                                                op: "add".into(),
                                                ir_type: ybt,
                                                children: vec![y_id, b],
                                                val_bits: None,
                                                name: None,
                                            });
                                            let outer = self.add_enode(ENodeKey {
                                                op: "add".into(),
                                                ir_type: en.ir_type,
                                                children: vec![x_id, yb],
                                                val_bits: None,
                                                name: None,
                                            });
                                            merges.push((root, outer));
                                        }
                                    }
                                }
                            }
                            "sub" => {
                                if self.is_zero(b) {
                                    merges.push((root, a));
                                } else if a == b {
                                    let z = *zero_eid.get_or_insert_with(|| self.add_enode(ENodeKey::const_key(0.0)));
                                    merges.push((root, z));
                                } else if self.is_zero(a) {
                                    let neg_b = self.add_enode(ENodeKey {
                                        op: "neg".into(),
                                        ir_type: en.ir_type,
                                        children: vec![b],
                                        val_bits: None,
                                        name: None,
                                    });
                                    merges.push((root, neg_b));
                                }
                            }
                            "mul" => {
                                if self.is_one(b) {
                                    merges.push((root, a));
                                } else if self.is_one(a) {
                                    merges.push((root, b));
                                } else if self.is_zero(a) || self.is_zero(b) {
                                    let z = *zero_eid.get_or_insert_with(|| self.add_enode(ENodeKey::const_key(0.0)));
                                    merges.push((root, z));
                                } else if self.is_neg_one(b) {
                                    let na = self.add_enode(ENodeKey {
                                        op: "neg".into(),
                                        ir_type: en.ir_type,
                                        children: vec![a],
                                        val_bits: None,
                                        name: None,
                                    });
                                    merges.push((root, na));
                                } else if self.is_neg_one(a) {
                                    let nb = self.add_enode(ENodeKey {
                                        op: "neg".into(),
                                        ir_type: en.ir_type,
                                        children: vec![b],
                                        val_bits: None,
                                        name: None,
                                    });
                                    merges.push((root, nb));
                                } else {
                                    let na_list = self.eclasses.get(&a).cloned().unwrap_or_default();
                                    for na in na_list {
                                        if na.op == "mul" && self.eclasses.len() < self.max_eclasses {
                                            let x_id = self.find(na.children[0]);
                                            let y_id = self.find(na.children[1]);
                                            let yt = self.eclass_type(y_id);
                                            let bt = self.eclass_type(b);
                                            let ybt = if yt == IRType::Vec || bt == IRType::Vec {
                                                IRType::Vec
                                            } else {
                                                IRType::Scalar
                                            };
                                            let yb = self.add_enode(ENodeKey {
                                                op: "mul".into(),
                                                ir_type: ybt,
                                                children: vec![y_id, b],
                                                val_bits: None,
                                                name: None,
                                            });
                                            let outer = self.add_enode(ENodeKey {
                                                op: "mul".into(),
                                                ir_type: en.ir_type,
                                                children: vec![x_id, yb],
                                                val_bits: None,
                                                name: None,
                                            });
                                            merges.push((root, outer));
                                        }
                                    }
                                }
                            }
                            "max" | "min" if a == b => {
                                merges.push((root, a));
                            }
                            _ => {}
                        }
                    } else if en.children.len() == 3 && en.op == "lerp" {
                        let a = self.find(en.children[0]);
                        let b = self.find(en.children[1]);
                        let w = self.find(en.children[2]);
                        if a == b || self.is_zero(w) {
                            merges.push((root, a));
                        } else if self.is_one(w) {
                            merges.push((root, b));
                        }
                    }
                }
            }
            if merges.is_empty() {
                break;
            }
            let mut any_new = false;
            for (r1, r2) in merges {
                if self.find(r1) != self.find(r2) {
                    self.merge(r1, r2);
                    any_new = true;
                }
            }
            self.rebuild();
            if !any_new {
                break;
            }
        }
    }

    pub fn extract(&mut self, root_eid: usize, required_type: Option<IRType>) -> Option<IRNodeJson> {
        let root = self.find(root_eid);
        type ScoreTuple = (usize, usize, String, IRNodeJson);
        let mut best: HashMap<(usize, IRType), ScoreTuple> = HashMap::new();
        let eclass_snapshot: Vec<(usize, Vec<ENodeKey>)> = self
            .eclasses
            .iter()
            .map(|(&k, v)| (k, v.clone()))
            .collect();

        let mut changed = true;
        while changed {
            changed = false;
            for (eid, enodes) in &eclass_snapshot {
                let cur_root = self.find(*eid);
                for en in enodes {
                    let mut cands: Vec<IRNodeJson> = Vec::new();
                    if en.children.is_empty() {
                        if en.op == "const" {
                            let mut v = en.const_val().unwrap_or(0.0);
                            v = v.clamp(-MAX_ABS_CONST, MAX_ABS_CONST);
                            if v == 0.0 {
                                v = 0.0;
                            }
                            cands.push(IRNodeJson {
                                op: "const".into(),
                                ir_type: IRType::Scalar,
                                args: Vec::new(),
                                value: Some(v),
                                name: None,
                            });
                        } else if en.op == "var" {
                            cands.push(IRNodeJson {
                                op: "var".into(),
                                ir_type: en.ir_type,
                                args: Vec::new(),
                                value: None,
                                name: en.name.clone(),
                            });
                        } else {
                            continue;
                        }
                    } else {
                        let mut pools: Vec<Vec<IRNodeJson>> = Vec::with_capacity(en.children.len());
                        let mut missing = false;
                        for &c in &en.children {
                            let cr = self.find(c);
                            let mut opts = Vec::new();
                            if is_reduction_unary(&en.op) {
                                if let Some(entry) = best.get(&(cr, IRType::Vec)) {
                                    opts.push(entry.3.clone());
                                }
                            } else {
                                for t in [IRType::Scalar, IRType::Vec] {
                                    if let Some(entry) = best.get(&(cr, t)) {
                                        opts.push(entry.3.clone());
                                    }
                                }
                            }
                            if opts.is_empty() {
                                missing = true;
                                break;
                            }
                            pools.push(opts);
                        }
                        if missing {
                            continue;
                        }
                        let mut combos: Vec<Vec<IRNodeJson>> = vec![Vec::new()];
                        for pool in &pools {
                            let mut next = Vec::new();
                            for prefix in &combos {
                                for opt in pool {
                                    let mut p2 = prefix.clone();
                                    p2.push(opt.clone());
                                    next.push(p2);
                                }
                            }
                            combos = next;
                        }
                        for mut child_nodes in combos {
                            if is_commutative(&en.op) && child_nodes.len() == 2 {
                                let k0 = (child_nodes[0].node_count(), child_nodes[0].depth(), child_nodes[0].canonical_json());
                                let k1 = (child_nodes[1].node_count(), child_nodes[1].depth(), child_nodes[1].canonical_json());
                                if k0 > k1 {
                                    child_nodes.swap(0, 1);
                                }
                            }
                            let arg_types: Vec<IRType> = child_nodes.iter().map(|n| n.ir_type).collect();
                            if let Some(out_t) = infer_op_type(&en.op, &arg_types) {
                                cands.push(IRNodeJson {
                                    op: en.op.clone(),
                                    ir_type: out_t,
                                    args: child_nodes,
                                    value: None,
                                    name: None,
                                });
                            }
                        }
                    }

                    for cand in cands {
                        let d = cand.depth();
                        let nc = cand.node_count();
                        if d > MAX_DEPTH || nc > MAX_NODES_PER_EXPR {
                            continue;
                        }
                        let cj = cand.canonical_json();
                        let key = (cur_root, cand.ir_type);
                        let better = match best.get(&key) {
                            None => true,
                            Some(prev) => (nc, d, cj.clone()) < (prev.0, prev.1, prev.2.clone()),
                        };
                        if better {
                            best.insert(key, (nc, d, cj, cand));
                            changed = true;
                        }
                    }
                }
            }
        }

        if required_type == Some(IRType::Scalar) {
            if let Some(entry) = best.get(&(root, IRType::Scalar)) {
                return Some(entry.3.clone());
            }
        }
        let mut opts: Vec<ScoreTuple> = [IRType::Scalar, IRType::Vec]
            .into_iter()
            .filter_map(|t| best.get(&(root, t)).cloned())
            .collect();
        opts.sort_by(|a, b| (&a.0, &a.1, &a.2).cmp(&(&b.0, &b.1, &b.2)));
        opts.into_iter().next().map(|x| x.3)
    }
}

pub fn canonicalize_ir_node(node: &IRNodeJson, max_iters: usize, max_eclasses: usize) -> IRNodeJson {
    let mut eg = EGraph::new(max_eclasses);
    let root = eg.add_ir(node);
    eg.saturate(max_iters);
    eg.extract(root, Some(node.ir_type)).unwrap_or_else(|| node.clone())
}

pub fn structural_hash_program(prog: &AlgIRProgramJson) -> String {
    let mut map = serde_json::Map::new();
    let d_val: serde_json::Value = serde_json::from_str(&prog.delta_expr.canonical_json()).unwrap_or_default();
    let m_val: serde_json::Value = serde_json::from_str(&prog.m_expr.canonical_json()).unwrap_or_default();
    let v_val: serde_json::Value = serde_json::from_str(&prog.v_expr.canonical_json()).unwrap_or_default();
    map.insert("delta_expr".into(), d_val);
    map.insert("m_expr".into(), m_val);
    map.insert("v_expr".into(), v_val);
    let json_str = serde_json::to_string(&serde_json::Value::Object(map)).unwrap_or_default();
    let mut h = Sha256::new();
    h.update(json_str.as_bytes());
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

pub fn canonicalize_program(prog: &AlgIRProgramJson, max_iters: usize, max_eclasses: usize) -> (AlgIRProgramJson, String) {
    let m_c = canonicalize_ir_node(&prog.m_expr, max_iters, max_eclasses);
    let v_c = canonicalize_ir_node(&prog.v_expr, max_iters, max_eclasses);
    let d_c = canonicalize_ir_node(&prog.delta_expr, max_iters, max_eclasses);
    let out = AlgIRProgramJson {
        name: prog.name.clone(),
        m_expr: m_c,
        v_expr: v_c,
        delta_expr: d_c,
    };
    let hash = structural_hash_program(&out);
    (out, hash)
}

pub fn canonicalize_batch_rayon(
    programs: &[AlgIRProgramJson],
    max_iters: usize,
    max_eclasses: usize,
) -> Vec<(AlgIRProgramJson, String)> {
    programs
        .par_iter()
        .map(|p| canonicalize_program(p, max_iters, max_eclasses))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonicalizes_double_neg_and_commutativity() {
        let g = IRNodeJson {
            op: "var".into(),
            ir_type: IRType::Vec,
            args: vec![],
            value: None,
            name: Some("g".into()),
        };
        let m = IRNodeJson {
            op: "var".into(),
            ir_type: IRType::Vec,
            args: vec![],
            value: None,
            name: Some("m".into()),
        };
        let zero = IRNodeJson {
            op: "const".into(),
            ir_type: IRType::Scalar,
            args: vec![],
            value: Some(0.0),
            name: None,
        };
        let neg1 = IRNodeJson {
            op: "neg".into(),
            ir_type: IRType::Vec,
            args: vec![g.clone()],
            value: None,
            name: None,
        };
        let neg2 = IRNodeJson {
            op: "neg".into(),
            ir_type: IRType::Vec,
            args: vec![neg1],
            value: None,
            name: None,
        };
        let add_zero = IRNodeJson {
            op: "add".into(),
            ir_type: IRType::Vec,
            args: vec![zero, neg2],
            value: None,
            name: None,
        };
        let canon = canonicalize_ir_node(&add_zero, 4, 512);
        assert_eq!(canon.op, "var");
        assert_eq!(canon.name.as_deref(), Some("g"));

        let a1 = IRNodeJson {
            op: "add".into(),
            ir_type: IRType::Vec,
            args: vec![g.clone(), m.clone()],
            value: None,
            name: None,
        };
        let a2 = IRNodeJson {
            op: "add".into(),
            ir_type: IRType::Vec,
            args: vec![m, g],
            value: None,
            name: None,
        };
        assert_eq!(
            canonicalize_ir_node(&a1, 4, 512).canonical_json(),
            canonicalize_ir_node(&a2, 4, 512).canonical_json()
        );
    }
}
