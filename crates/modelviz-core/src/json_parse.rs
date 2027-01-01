//! Minimal deterministic zero-dependency JSON parser for importing [`ModelGraph`] IR.

use std::collections::BTreeMap;

use crate::{
    CoverageStatus, DType, Dim, EdgeKind, ExecutionStats, ModelEdge, ModelFamily, ModelGraph,
    ModelNode, ModelVizError, NodeId, OpKind, ParameterStats, Provenance, Subgraph, TensorShape,
    TensorSpec,
};

/// Maximum accepted JSON IR payload size (32 MiB).
pub const MAX_JSON_BYTES: usize = 32 * 1024 * 1024;
/// Maximum allowed JSON nesting depth to prevent stack exhaustion.
pub const MAX_JSON_DEPTH: usize = 64;
/// Maximum allowed graph node count.
pub const MAX_GRAPH_NODES: usize = 50_000;
/// Maximum allowed graph edge count.
pub const MAX_GRAPH_EDGES: usize = 200_000;

#[derive(Debug, Clone, PartialEq)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Num(n) if *n >= 0.0 && n.is_finite() => Some(*n as u64),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Num(n) if n.is_finite() => Some(*n),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    fn as_obj(&self) -> Option<&BTreeMap<String, JsonVal>> {
        match self {
            Self::Obj(o) => Some(o),
            _ => None,
        }
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
            depth: 0,
        }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if b.is_ascii_whitespace() {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn err(&self, msg: &str) -> ModelVizError {
        ModelVizError::InvalidInput(format!("json parse error at byte {}: {msg}", self.pos))
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), ModelVizError> {
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(b) => Err(self.err(&format!(
                "expected '{}', got '{}'",
                expected as char, b as char
            ))),
            None => Err(self.err(&format!(
                "unexpected EOF waiting for '{}'",
                expected as char
            ))),
        }
    }

    fn parse_value(&mut self) -> Result<JsonVal, ModelVizError> {
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string().map(JsonVal::Str),
            Some(b't') => self.parse_literal(b"true", JsonVal::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", JsonVal::Bool(false)),
            Some(b'n') => self.parse_literal(b"null", JsonVal::Null),
            Some(b'-') | Some(b'0'..=b'9') => self.parse_number(),
            Some(b) => Err(self.err(&format!("unexpected character '{}'", b as char))),
            None => Err(self.err("unexpected EOF")),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonVal) -> Result<JsonVal, ModelVizError> {
        self.skip_ws();
        let end = self.pos.saturating_add(lit.len());
        match self.bytes.get(self.pos..end) {
            Some(slice) if slice == lit => {
                self.pos = end;
                Ok(val)
            }
            _ => Err(self.err("invalid literal")),
        }
    }

    fn parse_string(&mut self) -> Result<String, ModelVizError> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let Some(&esc) = self.bytes.get(self.pos) else {
                        return Err(self.err("unterminated escape sequence"));
                    };
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let end = self.pos.saturating_add(4);
                            let Some(hex_bytes) = self.bytes.get(self.pos..end) else {
                                return Err(self.err("short unicode escape"));
                            };
                            let hex_str = std::str::from_utf8(hex_bytes)
                                .map_err(|_| self.err("invalid utf8 in unicode escape"))?;
                            let code = u32::from_str_radix(hex_str, 16)
                                .map_err(|_| self.err("invalid hex in unicode escape"))?;
                            self.pos = end;
                            if let Some(ch) = char::from_u32(code) {
                                out.push(ch);
                            } else {
                                out.push('\u{FFFD}');
                            }
                        }
                        other => {
                            return Err(self.err(&format!(
                                "invalid escape character '{}'",
                                other as char
                            )))
                        }
                    }
                }
                c if c < 0x80 => out.push(c as char),
                _ => {
                    // Decode UTF-8 sequence starting at pos - 1
                    let start = self.pos - 1;
                    let remaining = &self.bytes[start..];
                    let s = match std::str::from_utf8(remaining) {
                        Ok(s) => s,
                        Err(e) => std::str::from_utf8(&remaining[..e.valid_up_to()])
                            .map_err(|_| self.err("invalid utf-8 in string"))?,
                    };
                    let Some(ch) = s.chars().next() else {
                        return Err(self.err("invalid utf-8 sequence"));
                    };
                    out.push(ch);
                    self.pos = start + ch.len_utf8();
                }
            }
        }
        Err(self.err("unterminated string"))
    }

    fn parse_number(&mut self) -> Result<JsonVal, ModelVizError> {
        self.skip_ws();
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        while let Some(&b) = self.bytes.get(self.pos) {
            if b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| self.err("invalid number"))?;
        let n = s
            .parse::<f64>()
            .map_err(|_| self.err(&format!("invalid number '{s}'")))?;
        Ok(JsonVal::Num(n))
    }

    fn parse_array(&mut self) -> Result<JsonVal, ModelVizError> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(self.err("maximum JSON nesting depth exceeded"));
        }
        self.depth += 1;
        self.expect_byte(b'[')?;
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth = self.depth.saturating_sub(1);
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(self.err("expected ',' or ']' in array")),
            }
        }
        self.depth = self.depth.saturating_sub(1);
        Ok(JsonVal::Arr(items))
    }

    fn parse_object(&mut self) -> Result<JsonVal, ModelVizError> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(self.err("maximum JSON nesting depth exceeded"));
        }
        self.depth += 1;
        self.expect_byte(b'{')?;
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth = self.depth.saturating_sub(1);
            return Ok(JsonVal::Obj(map));
        }
        loop {
            let key = self.parse_string()?;
            self.expect_byte(b':')?;
            let val = self.parse_value()?;
            map.insert(key, val);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(self.err("expected ',' or '}' in object")),
            }
        }
        self.depth = self.depth.saturating_sub(1);
        Ok(JsonVal::Obj(map))
    }
}

fn parse_family(s: &str) -> ModelFamily {
    match s.to_ascii_lowercase().as_str() {
        "cnn" | "resnet" | "vision" => ModelFamily::Cnn,
        "transformer" | "vit" | "llm" | "bert" | "gpt" => ModelFamily::Transformer,
        "unet" | "u-net" | "segmentation" => ModelFamily::UNet,
        "gnn" | "gat" | "gcn" | "mpnn" => ModelFamily::Gnn,
        "rnn" | "lstm" | "gru" => ModelFamily::Rnn,
        "classical_ensemble" | "sklearn" | "random_forest" | "ensemble" | "pipeline" => {
            ModelFamily::ClassicalEnsemble
        }
        _ => ModelFamily::Generic,
    }
}

fn parse_dtype(s: &str) -> DType {
    match s.to_ascii_lowercase().as_str() {
        "f16" | "float16" => DType::F16,
        "bf16" | "bfloat16" => DType::BF16,
        "f64" | "float64" => DType::F64,
        "i64" | "int64" => DType::I64,
        "i32" | "int32" => DType::I32,
        "i8" | "int8" => DType::I8,
        "u8" | "uint8" => DType::U8,
        "bool" => DType::Bool,
        _ => DType::F32,
    }
}

fn parse_shape_str(s: &str) -> TensorShape {
    let trimmed = s.trim().trim_start_matches('[').trim_end_matches(']');
    if trimmed.is_empty() {
        return TensorShape::new(Vec::new());
    }
    let dims = trimmed
        .split(',')
        .map(|part| {
            let p = part.trim();
            if p == "?" || p == "-1" || p.is_empty() {
                Dim::Dynamic
            } else if let Ok(v) = p.parse::<usize>() {
                Dim::Static(v)
            } else {
                Dim::Symbolic(p.to_string())
            }
        })
        .collect();
    TensorShape::new(dims)
}

fn parse_tensor(val: &JsonVal) -> Option<TensorSpec> {
    let obj = val.as_obj()?;
    let name = obj
        .get("name")
        .and_then(JsonVal::as_str)
        .unwrap_or("tensor")
        .to_string();
    let shape = match obj.get("shape") {
        Some(JsonVal::Str(s)) => parse_shape_str(s),
        Some(JsonVal::Arr(arr)) => {
            let dims = arr
                .iter()
                .map(|item| match item {
                    JsonVal::Num(n) if *n >= 0.0 && n.is_finite() => Dim::Static(*n as usize),
                    JsonVal::Str(s) if s == "?" => Dim::Dynamic,
                    JsonVal::Str(s) => Dim::Symbolic(s.clone()),
                    _ => Dim::Dynamic,
                })
                .collect();
            TensorShape::new(dims)
        }
        _ => return None,
    };
    let dtype = obj
        .get("dtype")
        .and_then(JsonVal::as_str)
        .map_or(DType::F32, parse_dtype);
    Some(TensorSpec::new(name, shape, dtype))
}

fn parse_coverage(s: &str) -> CoverageStatus {
    match s.to_ascii_lowercase().as_str() {
        "verified" => CoverageStatus::Verified,
        "inferred" => CoverageStatus::Inferred,
        "unresolved" => CoverageStatus::Unresolved,
        "unsupported" => CoverageStatus::Unsupported,
        "runtime_dependent" | "runtimedependent" => CoverageStatus::RuntimeDependent,
        _ => CoverageStatus::Inferred,
    }
}

fn parse_edge_kind(s: &str) -> EdgeKind {
    match s.to_ascii_lowercase().as_str() {
        "residual_skip" | "residual" => EdgeKind::ResidualSkip,
        "skip_concat" | "concat_skip" => EdgeKind::SkipConcat,
        "attention_map" | "attention" => EdgeKind::AttentionMap,
        "recurrent_state" | "recurrent" => EdgeKind::RecurrentState,
        "message_passing" | "gnn" => EdgeKind::MessagePassing,
        "ensemble_vote" | "vote" => EdgeKind::EnsembleVote,
        "control_flow" | "control" => EdgeKind::ControlFlow,
        _ => EdgeKind::DataFlow,
    }
}

fn parse_op_kind(obj: &BTreeMap<String, JsonVal>) -> OpKind {
    let op_type = obj
        .get("op_type")
        .and_then(JsonVal::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let op_text = obj
        .get("op")
        .and_then(JsonVal::as_str)
        .unwrap_or("op")
        .to_string();

    match op_type.as_str() {
        "input" => OpKind::Input,
        "output" => OpKind::Output,
        "conv2d" => {
            let k = obj.get("kernel").and_then(JsonVal::as_u64).unwrap_or(3) as usize;
            let s = obj.get("stride").and_then(JsonVal::as_u64).unwrap_or(1) as usize;
            let p = obj.get("padding").and_then(JsonVal::as_u64).unwrap_or(0) as usize;
            OpKind::Conv2d {
                kernel: (k, k),
                stride: (s, s),
                padding: (p, p),
            }
        }
        "conv_transpose2d" | "convtranspose2d" => {
            let k = obj.get("kernel").and_then(JsonVal::as_u64).unwrap_or(2) as usize;
            let s = obj.get("stride").and_then(JsonVal::as_u64).unwrap_or(2) as usize;
            OpKind::ConvTranspose2d {
                kernel: (k, k),
                stride: (s, s),
            }
        }
        "mha" | "attention" | "multi_head_attention" => {
            let heads = obj.get("heads").and_then(JsonVal::as_u64).unwrap_or(8) as usize;
            let head_dim = obj.get("head_dim").and_then(JsonVal::as_u64).unwrap_or(64) as usize;
            OpKind::MultiHeadAttention { heads, head_dim }
        }
        "linear" | "dense" => {
            let in_f = obj
                .get("in_features")
                .and_then(JsonVal::as_u64)
                .unwrap_or(0) as usize;
            let out_f = obj
                .get("out_features")
                .and_then(JsonVal::as_u64)
                .unwrap_or(0) as usize;
            OpKind::Linear {
                in_features: in_f,
                out_features: out_f,
            }
        }
        "norm" => OpKind::Norm { variant: op_text },
        "activation" => OpKind::Activation { name: op_text },
        "pool" => OpKind::Pool {
            variant: op_text,
            kernel: None,
        },
        "upsample" => OpKind::Upsample {
            scale: obj.get("scale").and_then(JsonVal::as_u64).unwrap_or(2) as usize,
            mode: "bilinear".to_string(),
        },
        "add" => OpKind::Add,
        "concat" => OpKind::Concat { dim: 1 },
        "flatten" => OpKind::Flatten,
        "embedding" => OpKind::Embedding { detail: op_text },
        "residual_block" => OpKind::ResidualBlock { variant: op_text },
        "message_passing" | "gnn" => OpKind::MessagePassing {
            variant: op_text,
            aggregation: obj
                .get("aggregation")
                .and_then(JsonVal::as_str)
                .unwrap_or("sum")
                .to_string(),
        },
        "recurrent" | "lstm" | "gru" | "rnn" => OpKind::RecurrentCell { variant: op_text },
        "decision_tree" | "tree" => OpKind::DecisionTree {
            max_depth: obj.get("max_depth").and_then(JsonVal::as_u64).unwrap_or(0) as usize,
            leaves: obj.get("leaves").and_then(JsonVal::as_u64).unwrap_or(0) as usize,
        },
        "ensemble_aggregator" | "voting" | "stacking" => OpKind::EnsembleAggregator {
            strategy: op_text,
        },
        "transform" | "scaler" => OpKind::Transform { name: op_text },
        "dropout" => OpKind::Dropout {
            rate_bps: obj.get("rate_bps").and_then(JsonVal::as_u64).unwrap_or(0) as u16,
        },
        _ => {
            // Heuristic fallback from `op` text for round-tripping serialized IR JSON
            let lower = op_text.to_ascii_lowercase();
            if lower == "input" {
                OpKind::Input
            } else if lower == "output" {
                OpKind::Output
            } else if lower.starts_with("add") {
                OpKind::Add
            } else if lower.starts_with("concat") {
                OpKind::Concat { dim: 1 }
            } else if lower.starts_with("flatten") {
                OpKind::Flatten
            } else if lower.starts_with("conv2d") {
                OpKind::Conv2d {
                    kernel: (3, 3),
                    stride: (1, 1),
                    padding: (1, 1),
                }
            } else if lower.starts_with("convt2d") || lower.contains("convtranspose") {
                OpKind::ConvTranspose2d {
                    kernel: (2, 2),
                    stride: (2, 2),
                }
            } else if lower.starts_with("mha") || lower.contains("attention") {
                OpKind::MultiHeadAttention {
                    heads: 8,
                    head_dim: 64,
                }
            } else if lower.starts_with("tree") {
                OpKind::DecisionTree {
                    max_depth: 0,
                    leaves: 0,
                }
            } else if lower.starts_with("aggregate") || lower.contains("voting") {
                OpKind::EnsembleAggregator { strategy: op_text }
            } else if lower.contains("norm") {
                OpKind::Norm { variant: op_text }
            } else if lower.contains("pool") {
                OpKind::Pool {
                    variant: op_text,
                    kernel: None,
                }
            } else if lower.contains("relu")
                || lower.contains("gelu")
                || lower.contains("silu")
                || lower.contains("sigmoid")
                || lower.contains("tanh")
                || lower.contains("softmax")
            {
                OpKind::Activation { name: op_text }
            } else {
                OpKind::Custom { name: op_text }
            }
        }
    }
}

/// Parses a JSON string representing a [`ModelGraph`] IR into the typed Rust representation.
pub fn graph_from_json(input: &str) -> Result<ModelGraph, ModelVizError> {
    if input.len() > MAX_JSON_BYTES {
        return Err(ModelVizError::InvalidInput(format!(
            "json payload exceeds maximum allowed size ({MAX_JSON_BYTES} bytes)"
        )));
    }
    let mut parser = Parser::new(input);
    let root = parser.parse_value()?;
    let obj = root
        .as_obj()
        .ok_or_else(|| ModelVizError::InvalidInput("root JSON value must be an object".into()))?;

    let name = obj
        .get("name")
        .and_then(JsonVal::as_str)
        .ok_or_else(|| ModelVizError::InvalidInput("missing required string field 'name'".into()))?;
    let family = obj
        .get("family")
        .and_then(JsonVal::as_str)
        .map_or(ModelFamily::Generic, parse_family);

    let mut graph = ModelGraph::new(name, family);
    if let Some(desc) = obj.get("description").and_then(JsonVal::as_str) {
        graph.description = desc.to_string();
    }

    if let Some(prov) = obj.get("provenance").and_then(JsonVal::as_obj) {
        graph.provenance = Provenance {
            framework: prov
                .get("framework")
                .and_then(JsonVal::as_str)
                .unwrap_or("unknown")
                .to_string(),
            framework_version: prov
                .get("framework_version")
                .and_then(JsonVal::as_str)
                .unwrap_or("0.0.0")
                .to_string(),
            extraction_mode: prov
                .get("extraction_mode")
                .and_then(JsonVal::as_str)
                .unwrap_or("unknown")
                .to_string(),
            tool_version: prov
                .get("tool_version")
                .and_then(JsonVal::as_str)
                .unwrap_or(env!("CARGO_PKG_VERSION"))
                .to_string(),
        };
    }

    if let Some(groups) = obj.get("groups").and_then(JsonVal::as_arr) {
        for gval in groups {
            let Some(gobj) = gval.as_obj() else {
                continue;
            };
            let gid = gobj
                .get("id")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| ModelVizError::InvalidInput("group missing 'id'".into()))?;
            let glabel = gobj
                .get("label")
                .and_then(JsonVal::as_str)
                .unwrap_or(gid);
            let mut sg = Subgraph::new(gid, glabel);
            if let Some(parent) = gobj.get("parent").and_then(JsonVal::as_str) {
                sg = sg.with_parent(parent);
            }
            if let Some(role) = gobj.get("role").and_then(JsonVal::as_str) {
                sg = sg.with_role(role);
            }
            graph.add_group(sg)?;
        }
    }

    if let Some(nodes) = obj.get("nodes").and_then(JsonVal::as_arr) {
        if nodes.len() > MAX_GRAPH_NODES {
            return Err(ModelVizError::InvalidInput(format!(
                "graph exceeds maximum allowed nodes ({MAX_GRAPH_NODES})"
            )));
        }
        for nval in nodes {
            let Some(nobj) = nval.as_obj() else {
                continue;
            };
            let id = nobj
                .get("id")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| ModelVizError::InvalidInput("node missing 'id'".into()))?;
            let label = nobj.get("name").and_then(JsonVal::as_str).unwrap_or(id);
            let op = parse_op_kind(nobj);
            let mut node = ModelNode::new(id, label, op);

            if let Some(group) = nobj.get("group").and_then(JsonVal::as_str) {
                node = node.in_group(group);
            }
            if let Some(cov) = nobj.get("coverage").and_then(JsonVal::as_str) {
                node = node.with_coverage(parse_coverage(cov));
            }
            if let Some(src) = nobj.get("source_location").and_then(JsonVal::as_str) {
                node.source_location = Some(src.to_string());
            }
            if let Some(pobj) = nobj.get("params").and_then(JsonVal::as_obj) {
                let total = pobj.get("total").and_then(JsonVal::as_u64).unwrap_or(0);
                let trainable = pobj
                    .get("trainable")
                    .and_then(JsonVal::as_u64)
                    .unwrap_or(total);
                let shared = pobj
                    .get("shared")
                    .and_then(JsonVal::as_bool)
                    .unwrap_or(false);
                node = node.with_params(ParameterStats {
                    total,
                    trainable,
                    shared,
                });
            }
            if let Some(eobj) = nobj.get("execution").and_then(JsonVal::as_obj) {
                node = node.with_execution(ExecutionStats {
                    flops: eobj.get("flops").and_then(JsonVal::as_u64),
                    activation_bytes: eobj.get("activation_bytes").and_then(JsonVal::as_u64),
                    latency_us: eobj.get("latency_us").and_then(JsonVal::as_f64),
                });
            }
            if let Some(ins) = nobj.get("inputs").and_then(JsonVal::as_arr) {
                for t in ins.iter().filter_map(parse_tensor) {
                    node = node.with_input(t);
                }
            }
            if let Some(outs) = nobj.get("outputs").and_then(JsonVal::as_arr) {
                for t in outs.iter().filter_map(parse_tensor) {
                    node = node.with_output(t);
                }
            }
            if let Some(meta) = nobj.get("metadata").and_then(JsonVal::as_obj) {
                for (k, v) in meta {
                    if let Some(s) = v.as_str() {
                        node = node.with_meta(k, s);
                    }
                }
            }
            graph.add_node(node)?;
        }
    }

    if let Some(edges) = obj.get("edges").and_then(JsonVal::as_arr) {
        if edges.len() > MAX_GRAPH_EDGES {
            return Err(ModelVizError::InvalidInput(format!(
                "graph exceeds maximum allowed edges ({MAX_GRAPH_EDGES})"
            )));
        }
        for eval in edges {
            let Some(eobj) = eval.as_obj() else {
                continue;
            };
            let id = eobj
                .get("id")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| ModelVizError::InvalidInput("edge missing 'id'".into()))?;
            let source = eobj
                .get("source")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| ModelVizError::InvalidInput("edge missing 'source'".into()))?;
            let target = eobj
                .get("target")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| ModelVizError::InvalidInput("edge missing 'target'".into()))?;
            let kind = eobj
                .get("kind")
                .and_then(JsonVal::as_str)
                .map_or(EdgeKind::DataFlow, parse_edge_kind);
            let mut edge = ModelEdge::new(id, source, target, kind);
            if let Some(lbl) = eobj.get("label").and_then(JsonVal::as_str) {
                edge = edge.with_label(lbl);
            }
            if let Some(t) = eobj.get("tensor").and_then(parse_tensor) {
                edge = edge.with_tensor(t);
            }
            graph.add_edge(edge)?;
        }
    }

    if let Some(ins) = obj.get("inputs").and_then(JsonVal::as_arr) {
        for v in ins {
            if let Some(s) = v.as_str() {
                graph.inputs.push(NodeId::new(s));
            }
        }
    }
    if let Some(outs) = obj.get("outputs").and_then(JsonVal::as_arr) {
        for v in outs {
            if let Some(s) = v.as_str() {
                graph.outputs.push(NodeId::new(s));
            }
        }
    }

    Ok(graph)
}
