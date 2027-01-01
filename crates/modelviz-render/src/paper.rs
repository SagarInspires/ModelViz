//! NeurIPS / ICML publication-grade vertical orthogonal diagram renderer.
//!
//! Inspired by *Attention Is All You Need* (Vaswani et al., 2017, Figure 1 & 2):
//! pure white canvas, bottom-to-top data flow, soft pastel blocks with crisp
//! `#111827` borders, orthogonal right-angle residual skip connections, light
//! stage enclosures, and serif figure captions — zero dashboard chrome.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use modelviz_core::{EdgeKind, ModelGraph, NodeCategory, NodeId, OpKind};

use crate::svg::xml_escape;

/// Returns `(fill_hex, stroke_hex)` using the classic NeurIPS pastel grammar.
const fn paper_palette(cat: NodeCategory) -> (&'static str, &'static str) {
    match cat {
        NodeCategory::Attention => ("#FDE6C4", "#111827"),     // warm amber/peach
        NodeCategory::Linear => ("#D9ECFF", "#111827"),        // soft sky blue
        NodeCategory::Normalization => ("#FEF3C7", "#111827"), // soft lemon
        NodeCategory::Structural => ("#FEF3C7", "#111827"),    // Add & Norm yellow
        NodeCategory::Embedding => ("#FADBD8", "#111827"),     // soft rose
        NodeCategory::Activation => ("#D1FAE5", "#111827"),    // soft mint
        NodeCategory::Convolution => ("#DCEBFA", "#111827"),   // soft ice blue
        NodeCategory::Pooling => ("#EDE9FE", "#111827"),       // soft lavender
        NodeCategory::Graph => ("#CFFAFE", "#111827"),         // soft cyan
        NodeCategory::Classical => ("#ECFCCB", "#111827"),     // soft sage
        NodeCategory::Recurrent => ("#FFE4E6", "#111827"),     // soft blush
        NodeCategory::Regularization => ("#F3F4F6", "#374151"),
        NodeCategory::Io => ("#FFFFFF", "#111827"),
        NodeCategory::Custom => ("#E5E7EB", "#111827"),
    }
}

/// Renders a [`ModelGraph`] in clean NeurIPS / ICML vertical paper style.
#[must_use]
pub fn render_paper_svg(graph: &ModelGraph) -> String {
    let mut svg = String::with_capacity(16_384);
    if graph.nodes.is_empty() {
        return "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"420\" height=\"120\" viewBox=\"0 0 420 120\"><rect width=\"420\" height=\"120\" fill=\"#FFFFFF\"/></svg>\n".to_string();
    }

    // Topological layer assignment (bottom = input, top = output)
    let mut in_deg: BTreeMap<&NodeId, usize> = BTreeMap::new();
    let mut adj: BTreeMap<&NodeId, Vec<&NodeId>> = BTreeMap::new();
    for n in &graph.nodes {
        in_deg.insert(&n.id, 0);
    }
    for e in &graph.edges {
        if e.kind.allows_cycle() {
            continue;
        }
        if let Some(d) = in_deg.get_mut(&e.target) {
            *d += 1;
            adj.entry(&e.source).or_default().push(&e.target);
        }
    }

    let mut queue: Vec<&NodeId> = graph
        .nodes
        .iter()
        .filter(|n| in_deg.get(&n.id).copied().unwrap_or(0) == 0)
        .map(|n| &n.id)
        .collect();
    let mut layers: BTreeMap<&NodeId, usize> = BTreeMap::new();
    let mut head = 0usize;
    while head < queue.len() {
        let u = queue[head];
        head += 1;
        let lu = layers.get(u).copied().unwrap_or(0);
        layers.entry(u).or_insert(lu);
        if let Some(nbrs) = adj.get(u) {
            for &v in nbrs {
                let lv = layers.entry(v).or_insert(0);
                if lu + 1 > *lv {
                    *lv = lu + 1;
                }
                if let Some(d) = in_deg.get_mut(v) {
                    *d = d.saturating_sub(1);
                    if *d == 0 {
                        queue.push(v);
                    }
                }
            }
        }
    }
    for n in &graph.nodes {
        layers.entry(&n.id).or_insert(0);
    }

    let max_layer = layers.values().copied().max().unwrap_or(0);
    let mut rows: Vec<Vec<&modelviz_core::ModelNode>> = vec![Vec::new(); max_layer + 1];
    for n in &graph.nodes {
        let l = layers.get(&n.id).copied().unwrap_or(0);
        if let Some(r) = rows.get_mut(l) {
            r.push(n);
        }
    }

    // Geometry: crisp vertical stack (bottom = layer 0, top = max_layer)
    let box_w = 204.0;
    let box_h = 44.0;
    let row_gap = 34.0;
    let col_gap = 40.0;
    let max_cols = rows.iter().map(Vec::len).max().unwrap_or(1);

    let has_skips = graph
        .edges
        .iter()
        .any(|e| matches!(e.kind, EdgeKind::ResidualSkip | EdgeKind::SkipConcat));
    let left_rail_pad = if has_skips { 88.0 } else { 48.0 };
    let right_pad = if graph.groups.is_empty() { 56.0 } else { 172.0 };
    let top_pad = 48.0;
    let caption_h = 62.0;

    let content_w = max_cols as f64 * box_w + max_cols.saturating_sub(1) as f64 * col_gap;
    let content_h = (max_layer + 1) as f64 * box_h + max_layer as f64 * row_gap;
    let total_w = (left_rail_pad + content_w + right_pad).max(460.0);
    let total_h = top_pad + content_h + caption_h;
    let center_x = left_rail_pad + content_w * 0.5;

    // Position nodes: layer 0 at bottom, max_layer at top
    let mut pos: BTreeMap<&NodeId, (f64, f64, f64, f64)> = BTreeMap::new(); // (x, y, w, h)
    for (layer_idx, row) in rows.iter().enumerate() {
        let inv = max_layer.saturating_sub(layer_idx);
        let y = top_pad + inv as f64 * (box_h + row_gap);
        let rw = row.len() as f64 * box_w + row.len().saturating_sub(1) as f64 * col_gap;
        let mut x = center_x - rw * 0.5;
        for node in row {
            let (w, h) = match node.op {
                OpKind::Input | OpKind::Output => (box_w * 0.84, 30.0),
                OpKind::Add | OpKind::Concat { .. } => (box_w, 30.0),
                _ => (box_w, box_h),
            };
            let nx = x + (box_w - w) * 0.5;
            let ny = y + (box_h - h) * 0.5;
            pos.insert(&node.id, (nx, ny, w, h));
            x += box_w + col_gap;
        }
    }

    // Header SVG
    let _ = writeln!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{total_w:.0}\" height=\"{total_h:.0}\" viewBox=\"0 0 {total_w:.1} {total_h:.1}\" role=\"img\" aria-label=\"{}\">",
        xml_escape(&graph.name)
    );
    svg.push_str(
        "  <defs>\n\
         \x20   <marker id=\"paper-arrow\" viewBox=\"0 0 10 10\" refX=\"8.5\" refY=\"5\" markerWidth=\"6\" markerHeight=\"6\" orient=\"auto\">\n\
         \x20     <path d=\"M 0 1.4 L 9 5 L 0 8.6 z\" fill=\"#111827\"/>\n\
         \x20   </marker>\n\
         \x20 </defs>\n",
    );
    let _ = writeln!(
        svg,
        "  <rect width=\"{total_w:.1}\" height=\"{total_h:.1}\" fill=\"#FFFFFF\"/>"
    );

    // 1. Subtle light-gray group enclosures (like Vaswani Fig. 1 Nx stack)
    for group in &graph.groups {
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut found = false;
        for n in &graph.nodes {
            if n.group.as_ref() == Some(&group.id) {
                if let Some(&(nx, ny, nw, nh)) = pos.get(&n.id) {
                    min_x = min_x.min(nx);
                    min_y = min_y.min(ny);
                    max_x = max_x.max(nx + nw);
                    max_y = max_y.max(ny + nh);
                    found = true;
                }
            }
        }
        if !found {
            continue;
        }
        let px = 22.0;
        let py = 10.0;
        let gx = min_x - px;
        let gy = min_y - py;
        let gw = (max_x - min_x) + px * 2.0;
        let gh = (max_y - min_y) + py * 2.0;
        let _ = writeln!(
            svg,
            "  <rect x=\"{gx:.1}\" y=\"{gy:.1}\" width=\"{gw:.1}\" height=\"{gh:.1}\" rx=\"12\" fill=\"#F3F4F6\" stroke=\"#374151\" stroke-width=\"1.15\"/>"
        );
        let _ = writeln!(
            svg,
            "  <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"start\" font-family=\"Georgia, 'Times New Roman', serif\" font-size=\"11\" font-style=\"italic\" fill=\"#374151\">{}</text>",
            gx + gw + 12.0,
            gy + gh * 0.5 + 4.0,
            xml_escape(&group.label)
        );
    }

    // 2. Orthogonal crisp arrows (vertical main flow + right-angle left residual rails)
    let mut skip_lane = 0usize;
    for edge in &graph.edges {
        let (Some(&(sx, sy, sw, sh)), Some(&(dx, dy, dw, dh))) =
            (pos.get(&edge.source), pos.get(&edge.target))
        else {
            continue;
        };
        let scx = sx + sw * 0.5;
        let dcx = dx + dw * 0.5;

        match edge.kind {
            EdgeKind::ResidualSkip | EdgeKind::SkipConcat => {
                // True NeurIPS orthogonal right-angle bypass along left side
                let rail_x = sx.min(dx) - 34.0 - (skip_lane % 3) as f64 * 12.0;
                skip_lane += 1;
                let y_start = sy - 10.0;
                let y_target = dy + dh * 0.5;
                let _ = writeln!(
                    svg,
                    "  <path d=\"M {scx:.1} {y_start:.1} L {rail_x:.1} {y_start:.1} L {rail_x:.1} {y_target:.1} L {dx:.1} {y_target:.1}\" fill=\"none\" stroke=\"#111827\" stroke-width=\"1.35\" stroke-linejoin=\"round\" marker-end=\"url(#paper-arrow)\"/>"
                );
            }
            _ => {
                let y1 = sy;
                let y2 = dy + dh;
                if (scx - dcx).abs() < 2.0 && y1 > y2 {
                    let _ = writeln!(
                        svg,
                        "  <line x1=\"{scx:.1}\" y1=\"{y1:.1}\" x2=\"{dcx:.1}\" y2=\"{y2:.1}\" stroke=\"#111827\" stroke-width=\"1.45\" marker-end=\"url(#paper-arrow)\"/>"
                    );
                } else {
                    let mid_y = (y1 + y2) * 0.5;
                    let _ = writeln!(
                        svg,
                        "  <path d=\"M {scx:.1} {y1:.1} L {scx:.1} {mid_y:.1} L {dcx:.1} {mid_y:.1} L {dcx:.1} {y2:.1}\" fill=\"none\" stroke=\"#111827\" stroke-width=\"1.45\" stroke-linejoin=\"round\" marker-end=\"url(#paper-arrow)\"/>"
                    );
                }
                let _ = sh;
            }
        }
    }

    // 3. Crisp pastel NeurIPS blocks with dark outlines and serif/sans academic text
    for node in &graph.nodes {
        let Some(&(x, y, w, h)) = pos.get(&node.id) else {
            continue;
        };
        let cx = x + w * 0.5;
        let cy = y + h * 0.5;
        let (fill, stroke) = paper_palette(node.category());

        match node.op {
            OpKind::Input => {
                let _ = writeln!(
                    svg,
                    "  <text x=\"{cx:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"Georgia, 'Times New Roman', serif\" font-size=\"13.5\" font-weight=\"400\" fill=\"#111827\">{}</text>",
                    cy + 4.0,
                    xml_escape(&node.name)
                );
                if let Some(t) = node.outputs.first().or_else(|| node.inputs.first()) {
                    let _ = writeln!(
                        svg,
                        "  <text x=\"{cx:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"ui-monospace, Consolas, monospace\" font-size=\"9.5\" fill=\"#4B5563\">{}</text>",
                        cy + 17.0,
                        xml_escape(&t.shape.compact_label())
                    );
                }
            }
            OpKind::Output => {
                let _ = writeln!(
                    svg,
                    "  <text x=\"{cx:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"Georgia, 'Times New Roman', serif\" font-size=\"13.5\" font-weight=\"400\" fill=\"#111827\">{}</text>",
                    cy + 2.0,
                    xml_escape(&node.name)
                );
                if let Some(t) = node.inputs.first().or_else(|| node.outputs.first()) {
                    let _ = writeln!(
                        svg,
                        "  <text x=\"{cx:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"ui-monospace, Consolas, monospace\" font-size=\"9.5\" fill=\"#4B5563\">{}</text>",
                        cy - 14.0,
                        xml_escape(&t.shape.compact_label())
                    );
                }
            }
            OpKind::Add => {
                let _ = writeln!(
                    svg,
                    "  <rect x=\"{x:.1}\" y=\"{y:.1}\" width=\"{w:.1}\" height=\"{h:.1}\" rx=\"6\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"1.4\"/>"
                );
                let _ = writeln!(
                    svg,
                    "  <text x=\"{cx:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"system-ui, -apple-system, 'Segoe UI', Helvetica, sans-serif\" font-size=\"12\" font-weight=\"600\" fill=\"#111827\">Add &amp; Norm</text>",
                    cy + 4.2
                );
            }
            _ => {
                let _ = writeln!(
                    svg,
                    "  <rect x=\"{x:.1}\" y=\"{y:.1}\" width=\"{w:.1}\" height=\"{h:.1}\" rx=\"6\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"1.4\"/>"
                );
                let has_sub = !node.op.signature().is_empty() && node.op.signature() != node.name;
                let title_y = if has_sub { cy - 2.0 } else { cy + 4.5 };
                let _ = writeln!(
                    svg,
                    "  <text x=\"{cx:.1}\" y=\"{title_y:.1}\" text-anchor=\"middle\" font-family=\"system-ui, -apple-system, 'Segoe UI', Helvetica, sans-serif\" font-size=\"12\" font-weight=\"600\" fill=\"#111827\">{}</text>",
                    xml_escape(&node.name)
                );
                if has_sub {
                    let mut sub = node.op.signature();
                    if node.params.total > 0 {
                        sub.push_str(&format!(" · {}", ModelGraph::format_count(node.params.total)));
                    }
                    let _ = writeln!(
                        svg,
                        "  <text x=\"{cx:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"ui-monospace, Consolas, monospace\" font-size=\"9.2\" fill=\"#374151\">{}</text>",
                        cy + 12.0,
                        xml_escape(&sub)
                    );
                }
            }
        }
    }

    // 4. Classic LaTeX-style Figure caption centered underneath (auto-wrapped width)
    let summary = graph.summary();
    let caption = format!(
        "Figure 1: {} ({} nodes, {} params{}).",
        graph.name,
        summary.node_count,
        ModelGraph::format_count(summary.total_params),
        if summary.total_flops > 0 {
            format!(", {} FLOPs", ModelGraph::format_count(summary.total_flops))
        } else {
            String::new()
        }
    );
    let _ = writeln!(
        svg,
        "  <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"Georgia, 'Times New Roman', serif\" font-size=\"11.5\" fill=\"#111827\">{}</text>",
        total_w * 0.5,
        total_h - 18.0,
        xml_escape(&caption)
    );

    svg.push_str("</svg>\n");
    svg
}
