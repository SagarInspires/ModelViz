//! Deterministic zero-dependency JSON serialization for IR and validation reports.

use std::fmt::Write as _;

use crate::{ModelGraph, TensorSpec, ValidationReport};

/// Escapes a string for safe inclusion inside JSON double quotes.
#[must_use]
pub fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 2);
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn write_tensor_json(out: &mut String, spec: &TensorSpec) {
    let _ = write!(
        out,
        "{{\"name\":\"{}\",\"shape\":\"{}\",\"dtype\":\"{}\"}}",
        json_escape(&spec.name),
        json_escape(&spec.shape.compact_label()),
        spec.dtype.label()
    );
}

/// Serializes a [`ModelGraph`] to deterministic JSON.
#[must_use]
pub fn graph_to_json(graph: &ModelGraph) -> String {
    let summary = graph.summary();
    let mut out = String::with_capacity(2048);

    out.push_str("{\n");
    let _ = writeln!(out, "  \"name\": \"{}\",", json_escape(&graph.name));
    let _ = writeln!(
        out,
        "  \"description\": \"{}\",",
        json_escape(&graph.description)
    );
    let _ = writeln!(out, "  \"family\": \"{}\",", graph.family.label());

    let _ = writeln!(
        out,
        "  \"summary\": {{\"nodes\": {}, \"edges\": {}, \"groups\": {}, \"total_params\": {}, \"trainable_params\": {}, \"total_flops\": {}, \"verified_nodes\": {}, \"non_verified_nodes\": {}}},",
        summary.node_count,
        summary.edge_count,
        summary.group_count,
        summary.total_params,
        summary.trainable_params,
        summary.total_flops,
        summary.verified_nodes,
        summary.non_verified_nodes
    );

    let _ = writeln!(
        out,
        "  \"provenance\": {{\"framework\": \"{}\", \"framework_version\": \"{}\", \"extraction_mode\": \"{}\", \"tool_version\": \"{}\"}},",
        json_escape(&graph.provenance.framework),
        json_escape(&graph.provenance.framework_version),
        json_escape(&graph.provenance.extraction_mode),
        json_escape(&graph.provenance.tool_version)
    );

    // Groups
    out.push_str("  \"groups\": [");
    for (i, g) in graph.groups.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let parent = g
            .parent
            .as_ref()
            .map_or("null".to_string(), |p| format!("\"{}\"", json_escape(&p.0)));
        let role = g
            .role
            .as_deref()
            .map_or("null".to_string(), |r| format!("\"{}\"", json_escape(r)));
        let _ = write!(
            out,
            "{{\"id\": \"{}\", \"label\": \"{}\", \"parent\": {parent}, \"role\": {role}}}",
            json_escape(&g.id.0),
            json_escape(&g.label)
        );
    }
    out.push_str("],\n");

    // Nodes
    out.push_str("  \"nodes\": [\n");
    for (i, n) in graph.nodes.iter().enumerate() {
        let _ = write!(
            out,
            "    {{\"id\": \"{}\", \"name\": \"{}\", \"op\": \"{}\", \"category\": \"{}\", \"coverage\": \"{}\", \"params\": {{\"total\": {}, \"trainable\": {}, \"shared\": {}}}, \"inputs\": [",
            json_escape(&n.id.0),
            json_escape(&n.name),
            json_escape(&n.op.signature()),
            json_escape(n.category().label()),
            n.coverage.label(),
            n.params.total,
            n.params.trainable,
            n.params.shared
        );
        for (j, t) in n.inputs.iter().enumerate() {
            if j > 0 {
                out.push_str(", ");
            }
            write_tensor_json(&mut out, t);
        }
        out.push_str("], \"outputs\": [");
        for (j, t) in n.outputs.iter().enumerate() {
            if j > 0 {
                out.push_str(", ");
            }
            write_tensor_json(&mut out, t);
        }
        out.push_str("], \"group\": ");
        match &n.group {
            Some(g) => {
                let _ = write!(out, "\"{}\"", json_escape(&g.0));
            }
            None => out.push_str("null"),
        }
        out.push('}');
        if i + 1 < graph.nodes.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("  ],\n");

    // Edges
    out.push_str("  \"edges\": [\n");
    for (i, e) in graph.edges.iter().enumerate() {
        let _ = write!(
            out,
            "    {{\"id\": \"{}\", \"source\": \"{}\", \"target\": \"{}\", \"kind\": \"{}\"",
            json_escape(&e.id.0),
            json_escape(&e.source.0),
            json_escape(&e.target.0),
            e.kind.label()
        );
        if let Some(ref lbl) = e.label {
            let _ = write!(out, ", \"label\": \"{}\"", json_escape(lbl));
        }
        if let Some(ref t) = e.tensor {
            out.push_str(", \"tensor\": ");
            write_tensor_json(&mut out, t);
        }
        out.push('}');
        if i + 1 < graph.edges.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("  ]\n");
    out.push_str("}\n");

    out
}

/// Serializes a [`ValidationReport`] to deterministic JSON.
#[must_use]
pub fn validation_to_json(report: &ValidationReport) -> String {
    let mut out = String::with_capacity(512);
    out.push_str("{\n");
    let _ = writeln!(
        out,
        "  \"model_name\": \"{}\",",
        json_escape(&report.model_name)
    );
    let _ = writeln!(out, "  \"is_valid\": {},", report.is_valid);
    let _ = writeln!(
        out,
        "  \"verified_coverage_pct\": {:.2},",
        report.verified_coverage_pct
    );
    out.push_str("  \"issues\": [");
    for (i, issue) in report.issues.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let _ = write!(
            out,
            "{{\"severity\": \"{}\", \"code\": \"{}\", \"message\": \"{}\"}}",
            issue.severity.label(),
            json_escape(&issue.code),
            json_escape(&issue.message)
        );
    }
    out.push_str("]\n}\n");
    out
}
