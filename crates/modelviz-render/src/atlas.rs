//! True research-paper visual atlas renderer (`style = "atlas"`).
//!
//! Draws genuine CVPR / NeurIPS / Nature-style *visual* architecture illustrations
//! rather than generic connected boxes:
//! - **CNNs / U-Nets:** Isometric 3D tensor volume cuboids whose height reflects
//!   spatial resolution `(H)` and whose depth/thickness reflects channel count `(C)`.
//! - **Transformers:** Stacked parallel multi-head attention plates with explicit
//!   `Q`, `K`, `V` split lines and `QKᵀ/√dₖ` formula annotations.
//! - **Residual / Concat merges:** Crisp circular `⊕` and `‖` mathematical junctions.

use std::fmt::Write as _;

use modelviz_core::{EdgeKind, ModelFamily, ModelGraph, NodeCategory, OpKind};

use crate::svg::xml_escape;

/// `(front_hex, top_hex, side_hex, stroke_hex)` shaded faces for isometric 3D tensor slabs.
const fn slab_colors(cat: NodeCategory) -> (&'static str, &'static str, &'static str, &'static str) {
    match cat {
        NodeCategory::Io => ("#E2E8F0", "#F1F5F9", "#CBD5E1", "#334155"),
        NodeCategory::Convolution => ("#93C5FD", "#BFDBFE", "#60A5FA", "#1E3A8A"),
        NodeCategory::Pooling => ("#C4B5FD", "#DDD6FE", "#A78BFA", "#4C1D95"),
        NodeCategory::Attention => ("#FDBA74", "#FED7AA", "#FB923C", "#7C2D12"),
        NodeCategory::Linear => ("#6EE7B7", "#A7F3D0", "#34D399", "#065F46"),
        NodeCategory::Embedding => ("#FCA5A5", "#FECACA", "#F87171", "#7F1D1D"),
        NodeCategory::Normalization => ("#FDE68A", "#FEF3C7", "#FCD34D", "#78350F"),
        NodeCategory::Activation => ("#99F6E4", "#CCFBF1", "#5EEAD4", "#115E59"),
        NodeCategory::Graph => ("#67E8F9", "#A5F3FC", "#22D3EE", "#164E63"),
        NodeCategory::Classical => ("#BEF264", "#D9F99D", "#A3E635", "#3F6212"),
        _ => ("#CBD5E1", "#E2E8F0", "#94A3B8", "#334155"),
    }
}

/// Draws a true isometric 3D tensor volume cuboid with shaded front/top/right faces.
fn draw_cuboid(
    svg: &mut String,
    x: f64,
    cy: f64,
    thickness: f64,
    height: f64,
    depth: f64,
    cat: NodeCategory,
) {
    let (front, top, side, stroke) = slab_colors(cat);
    let dx = depth * 0.62;
    let dy = depth * 0.44;
    let y_top = cy - height * 0.5;
    let y_bot = cy + height * 0.5;

    // Front face
    let _ = writeln!(
        svg,
        "  <rect x=\"{x:.1}\" y=\"{y_top:.1}\" width=\"{thickness:.1}\" height=\"{height:.1}\" fill=\"{front}\" stroke=\"{stroke}\" stroke-width=\"1.1\" stroke-linejoin=\"round\"/>"
    );
    // Top parallelogram
    let _ = writeln!(
        svg,
        "  <polygon points=\"{x:.1},{y_top:.1} {:.1},{:.1} {:.1},{:.1} {:.1},{y_top:.1}\" fill=\"{top}\" stroke=\"{stroke}\" stroke-width=\"1.05\" stroke-linejoin=\"round\"/>",
        x + dx,
        y_top - dy,
        x + thickness + dx,
        y_top - dy,
        x + thickness,
    );
    // Right side parallelogram
    let _ = writeln!(
        svg,
        "  <polygon points=\"{:.1},{y_top:.1} {:.1},{:.1} {:.1},{:.1} {:.1},{y_bot:.1}\" fill=\"{side}\" stroke=\"{stroke}\" stroke-width=\"1.05\" stroke-linejoin=\"round\"/>",
        x + thickness,
        x + thickness + dx,
        y_top - dy,
        x + thickness + dx,
        y_bot - dy,
        x + thickness,
    );
}

/// Draws stacked offset plates representing multi-head scaled dot-product attention (`Q, K, V`).
fn draw_mha_stack(svg: &mut String, cx: f64, cy: f64, w: f64, h: f64, heads: usize) {
    let plates = heads.clamp(3, 5);
    let (front, top, _side, stroke) = slab_colors(NodeCategory::Attention);
    for i in (0..plates).rev() {
        let ox = i as f64 * 5.0;
        let oy = -(i as f64 * 4.5);
        let x = cx - w * 0.5 + ox - 8.0;
        let y = cy - h * 0.5 + oy + 8.0;
        let fill = if i == 0 { front } else { top };
        let _ = writeln!(
            svg,
            "  <rect x=\"{x:.1}\" y=\"{y:.1}\" width=\"{w:.1}\" height=\"{h:.1}\" rx=\"6\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"1.15\"/>"
        );
    }
    let fx = cx - w * 0.5 - 8.0;
    let fy = cy - h * 0.5 + 8.0;
    // Q / K / V mini input stubs entering the bottom of the front plate
    for (idx, lbl) in ["Q", "K", "V"].iter().enumerate() {
        let sx = fx + w * (0.22 + idx as f64 * 0.28);
        let _ = writeln!(
            svg,
            "  <line x1=\"{sx:.1}\" y1=\"{:.1}\" x2=\"{sx:.1}\" y2=\"{:.1}\" stroke=\"#7C2D12\" stroke-width=\"1.2\"/>",
            fy + h,
            fy + h + 13.0
        );
        let _ = writeln!(
            svg,
            "  <text x=\"{sx:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"Georgia,serif\" font-size=\"9.5\" font-style=\"italic\" font-weight=\"700\" fill=\"#7C2D12\">{lbl}</text>",
            fy + h + 24.0
        );
    }
    let _ = writeln!(
        svg,
        "  <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"system-ui,sans-serif\" font-size=\"10.5\" font-weight=\"700\" fill=\"#431407\">Multi-Head Attention</text>",
        fx + w * 0.5,
        fy + h * 0.42
    );
    let _ = writeln!(
        svg,
        "  <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"Georgia,serif\" font-size=\"9.5\" font-style=\"italic\" fill=\"#7C2D12\">softmax(QK^T / sqrt(d_k)) V  (h={heads})</text>",
        fx + w * 0.5,
        fy + h * 0.72
    );
}

/// Draws a crisp node-edge message-passing motif for GNN / graph convolution layers.
fn draw_gnn_glyph(svg: &mut String, cx: f64, cy: f64, w: f64, h: f64) {
    let (front, _top, _side, stroke) = slab_colors(NodeCategory::Graph);
    let x = cx - w * 0.5;
    let y = cy - h * 0.5;
    let _ = writeln!(
        svg,
        "  <rect x=\"{x:.1}\" y=\"{y:.1}\" width=\"{w:.1}\" height=\"{h:.1}\" rx=\"8\" fill=\"{front}\" fill-opacity=\"0.35\" stroke=\"{stroke}\" stroke-width=\"1.2\"/>"
    );
    let pts = [
        (cx - w * 0.28, cy - h * 0.22),
        (cx + w * 0.24, cy - h * 0.24),
        (cx, cy),
        (cx - w * 0.24, cy + h * 0.24),
        (cx + w * 0.28, cy + h * 0.20),
    ];
    let edges = [(0, 2), (1, 2), (3, 2), (4, 2), (0, 1), (3, 4)];
    for (a, b) in edges {
        let _ = writeln!(
            svg,
            "  <line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"{stroke}\" stroke-width=\"1.25\"/>",
            pts[a].0, pts[a].1, pts[b].0, pts[b].1
        );
    }
    for (i, (px, py)) in pts.iter().enumerate() {
        let r = if i == 2 { 6.5 } else { 4.5 };
        let fill = if i == 2 { stroke } else { "#FFFFFF" };
        let _ = writeln!(
            svg,
            "  <circle cx=\"{px:.1}\" cy=\"{py:.1}\" r=\"{r:.1}\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"1.3\"/>"
        );
    }
}

/// Computes visual `(thickness, height, depth)` for a 3D feature-map slab from real tensor shape.
fn tensor_slab_dims(node: &modelviz_core::ModelNode) -> (f64, f64, f64, String) {
    let shape = node
        .outputs
        .first()
        .or_else(|| node.inputs.first())
        .map(|t| &t.shape);

    if let Some(sh) = shape {
        if let Some((h, w)) = sh.spatial_hw() {
            let c = sh.visual_channels().unwrap_or(64);
            let vis_h = (36.0 + (h.max(1) as f64).log2() * 14.5).clamp(44.0, 162.0);
            let vis_t = (14.0 + (c.max(1) as f64).log2() * 5.2).clamp(16.0, 62.0);
            let vis_d = (18.0 + (w.max(1) as f64).log2() * 3.8).clamp(20.0, 44.0);
            return (vis_t, vis_h, vis_d, format!("{h}×{w}×{c}"));
        }
        if let Some(c) = sh.visual_channels() {
            let vis_t = (16.0 + (c.max(1) as f64).log2() * 3.2).clamp(18.0, 42.0);
            let vis_h = 84.0;
            return (vis_t, vis_h, 24.0, format!("{c}"));
        }
    }
    (28.0, 72.0, 26.0, String::new())
}

/// Renders a true visual research-paper atlas SVG for CNNs, ResNets, U-Nets, and Transformers.
#[must_use]
pub fn render_atlas_svg(graph: &ModelGraph) -> String {
    let mut svg = String::with_capacity(20_480);
    if graph.nodes.is_empty() {
        return "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"420\" height=\"120\" viewBox=\"0 0 420 120\"><rect width=\"420\" height=\"120\" fill=\"#FFFFFF\"/></svg>\n".to_string();
    }

    if graph.family == ModelFamily::UNet {
        return render_unet_atlas(graph);
    }

    // Horizontal CVPR / NeurIPS tensor-volume strip (left → right)
    let gap = 54.0;
    let cy = 190.0;
    let mut items: Vec<(&modelviz_core::ModelNode, f64, f64, f64, f64, f64, String)> = Vec::new();
    let mut cursor_x = 58.0;

    for node in &graph.nodes {
        let (t, h, d, dim_lbl) = match node.op {
            OpKind::Add | OpKind::Concat { .. } => (30.0, 30.0, 0.0, String::new()),
            OpKind::MultiHeadAttention { .. } => (186.0, 66.0, 24.0, String::new()),
            _ if node.category() == NodeCategory::Graph => (82.0, 74.0, 0.0, String::new()),
            _ => tensor_slab_dims(node),
        };
        let cx = cursor_x + t * 0.5;
        items.push((node, cursor_x, cx, t, h, d, dim_lbl));
        cursor_x += t + d * 0.62 + gap;
    }

    let total_w = (cursor_x + 28.0).max(760.0);
    let total_h = 372.0;

    let _ = writeln!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{total_w:.0}\" height=\"{total_h:.0}\" viewBox=\"0 0 {total_w:.1} {total_h:.1}\" role=\"img\" aria-label=\"{}\">",
        xml_escape(&graph.name)
    );
    svg.push_str(
        "  <defs>\n\
         \x20   <marker id=\"atlas-arr\" viewBox=\"0 0 10 10\" refX=\"8.5\" refY=\"5\" markerWidth=\"6\" markerHeight=\"6\" orient=\"auto\">\n\
         \x20     <path d=\"M 0 1.4 L 9 5 L 0 8.6 z\" fill=\"#1E293B\"/>\n\
         \x20   </marker>\n\
         \x20   <marker id=\"atlas-skip\" viewBox=\"0 0 10 10\" refX=\"8.5\" refY=\"5\" markerWidth=\"6\" markerHeight=\"6\" orient=\"auto\">\n\
         \x20     <path d=\"M 0 1.4 L 9 5 L 0 8.6 z\" fill=\"#B91C1C\"/>\n\
         \x20   </marker>\n\
         \x20 </defs>\n",
    );
    let _ = writeln!(
        svg,
        "  <rect width=\"{total_w:.1}\" height=\"{total_h:.1}\" fill=\"#FFFFFF\"/>"
    );

    // Subtle academic title
    let _ = writeln!(
        svg,
        "  <text x=\"32\" y=\"34\" font-family=\"Georgia, 'Times New Roman', serif\" font-size=\"18\" font-weight=\"700\" fill=\"#0F172A\">{}</text>",
        xml_escape(&graph.name)
    );
    let subtitle = match graph.family {
        ModelFamily::Gnn => "Node-edge message-passing motif; feature bars ~ log2(channels)",
        ModelFamily::Transformer => "Stacked multi-head attention plates (Q/K/V) and residual blocks",
        _ => "3D tensor volume height ~ log2(H), slab width ~ log2(channels)",
    };
    let _ = writeln!(
        svg,
        "  <text x=\"32\" y=\"52\" font-family=\"Georgia, 'Times New Roman', serif\" font-size=\"11\" font-style=\"italic\" fill=\"#475569\">{subtitle}</text>"
    );

    // Map node ID -> (x_left, cx, right_edge, top_y) and layout index
    let mut geom: std::collections::BTreeMap<&str, (f64, f64, f64, f64)> =
        std::collections::BTreeMap::new();
    let mut node_idx: std::collections::BTreeMap<&str, usize> =
        std::collections::BTreeMap::new();
    for (idx, (node, x, cx, t, h, d, _dim)) in items.iter().enumerate() {
        let right = x + t + d * 0.62;
        let top_y = cy - h * 0.5 - d * 0.44;
        geom.insert(node.id.as_str(), (*x, *cx, right, top_y));
        node_idx.insert(node.id.as_str(), idx);
    }

    // Residual / skip arcs above slabs (crisp curved red paper arrows)
    let mut skip_i = 0usize;
    for edge in &graph.edges {
        if !matches!(edge.kind, EdgeKind::ResidualSkip | EdgeKind::SkipConcat) {
            continue;
        }
        let (Some(&(_, scx, _, st)), Some(&(_, dcx, _, dt))) =
            (geom.get(edge.source.as_str()), geom.get(edge.target.as_str()))
        else {
            continue;
        };
        let min_x = scx.min(dcx);
        let max_x = scx.max(dcx);
        let span_top = geom
            .values()
            .filter(|&&(_, cx, _, _)| cx >= min_x && cx <= max_x)
            .map(|&(_, _, _, ty)| ty)
            .fold(st.min(dt), f64::min);
        let arc_y = span_top - 34.0 - (skip_i % 3) as f64 * 18.0;
        skip_i += 1;
        let _ = writeln!(
            svg,
            "  <path d=\"M {scx:.1} {st:.1} C {scx:.1} {arc_y:.1}, {dcx:.1} {arc_y:.1}, {dcx:.1} {dt:.1}\" fill=\"none\" stroke=\"#B91C1C\" stroke-width=\"1.5\" stroke-dasharray=\"5,3\" marker-end=\"url(#atlas-skip)\"/>"
        );
        let lbl = edge.label.as_deref().unwrap_or("identity");
        let _ = writeln!(
            svg,
            "  <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"Georgia,serif\" font-size=\"9.5\" font-style=\"italic\" fill=\"#991B1B\">{}</text>",
            (scx + dcx) * 0.5,
            arc_y - 4.0,
            xml_escape(lbl)
        );
    }

    // Main horizontal arrows for adjacent nodes; curved arcs for non-adjacent / fan-out / unresolved edges
    let mut branch_i = 0usize;
    for edge in &graph.edges {
        if matches!(edge.kind, EdgeKind::ResidualSkip | EdgeKind::SkipConcat) {
            continue;
        }
        let (Some(&(_, scx, s_right, st)), Some(&(d_left, dcx, _, dt))) =
            (geom.get(edge.source.as_str()), geom.get(edge.target.as_str()))
        else {
            continue;
        };
        let is_unresolved = edge.label.as_deref() == Some("unresolved");
        let s_i = node_idx.get(edge.source.as_str()).copied().unwrap_or(0);
        let d_i = node_idx.get(edge.target.as_str()).copied().unwrap_or(0);
        let stroke = if is_unresolved { "#64748B" } else { "#1E293B" };
        let dash = if is_unresolved { " stroke-dasharray=\"4,3\"" } else { "" };

        if d_i == s_i + 1 && d_left > s_right {
            let _ = writeln!(
                svg,
                "  <line x1=\"{:.1}\" y1=\"{cy:.1}\" x2=\"{:.1}\" y2=\"{cy:.1}\" stroke=\"{stroke}\" stroke-width=\"1.35\"{dash} marker-end=\"url(#atlas-arr)\"/>",
                s_right + 3.0,
                d_left - 4.0
            );
            if is_unresolved {
                let _ = writeln!(
                    svg,
                    "  <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"Georgia,serif\" font-size=\"8.5\" font-style=\"italic\" fill=\"#64748B\">unresolved</text>",
                    (s_right + d_left) * 0.5,
                    cy - 6.0
                );
            }
        } else if d_i != s_i {
            // Non-adjacent branch / fan-out / fan-in: route cleanly above all intermediate slabs
            let min_x = scx.min(dcx);
            let max_x = scx.max(dcx);
            let span_top = geom
                .values()
                .filter(|&&(_, cx, _, _)| cx >= min_x && cx <= max_x)
                .map(|&(_, _, _, ty)| ty)
                .fold(st.min(dt), f64::min);
            let arc_y = span_top - 24.0 - (branch_i % 4) as f64 * 16.0;
            branch_i += 1;
            let _ = writeln!(
                svg,
                "  <path d=\"M {scx:.1} {st:.1} C {scx:.1} {arc_y:.1}, {dcx:.1} {arc_y:.1}, {dcx:.1} {dt:.1}\" fill=\"none\" stroke=\"{stroke}\" stroke-width=\"1.25\"{dash} marker-end=\"url(#atlas-arr)\"/>"
            );
            if let Some(lbl) = edge.label.as_deref() {
                let _ = writeln!(
                    svg,
                    "  <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"Georgia,serif\" font-size=\"8.5\" font-style=\"italic\" fill=\"{stroke}\">{}</text>",
                    (scx + dcx) * 0.5,
                    arc_y - 3.0,
                    xml_escape(lbl)
                );
            }
        }
    }

    // Draw actual visual glyphs!
    for (node, x, cx, t, h, d, dim_lbl) in &items {
        match node.op {
            OpKind::Add | OpKind::Concat { .. } => {
                let _ = writeln!(
                    svg,
                    "  <circle cx=\"{cx:.1}\" cy=\"{cy:.1}\" r=\"14\" fill=\"#FEF3C7\" stroke=\"#92400E\" stroke-width=\"1.5\"/>"
                );
                if matches!(node.op, OpKind::Add) {
                    // Crisp vector plus sign (zero missing Unicode glyph tofu in any renderer)
                    let _ = writeln!(
                        svg,
                        "  <line x1=\"{:.1}\" y1=\"{cy:.1}\" x2=\"{:.1}\" y2=\"{cy:.1}\" stroke=\"#78350F\" stroke-width=\"2.0\"/>",
                        cx - 7.0,
                        cx + 7.0
                    );
                    let _ = writeln!(
                        svg,
                        "  <line x1=\"{cx:.1}\" y1=\"{:.1}\" x2=\"{cx:.1}\" y2=\"{:.1}\" stroke=\"#78350F\" stroke-width=\"2.0\"/>",
                        cy - 7.0,
                        cy + 7.0
                    );
                } else {
                    let _ = writeln!(
                        svg,
                        "  <line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"#78350F\" stroke-width=\"1.8\"/>",
                        cx - 3.0,
                        cy - 6.5,
                        cx - 3.0,
                        cy + 6.5
                    );
                    let _ = writeln!(
                        svg,
                        "  <line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"#78350F\" stroke-width=\"1.8\"/>",
                        cx + 3.0,
                        cy - 6.5,
                        cx + 3.0,
                        cy + 6.5
                    );
                }
            }
            OpKind::MultiHeadAttention { heads, .. } => {
                draw_mha_stack(&mut svg, *cx, cy, *t, *h, heads);
            }
            _ if node.category() == NodeCategory::Graph => {
                draw_gnn_glyph(&mut svg, *cx, cy, *t, *h);
            }
            _ => {
                draw_cuboid(&mut svg, *x, cy, *t, *h, *d, node.category());
            }
        }

        // Clean label + dimension readout below the visual slab
        let lbl_x = x + t * 0.5 + d * 0.25;
        let _ = writeln!(
            svg,
            "  <text x=\"{lbl_x:.1}\" y=\"300\" text-anchor=\"middle\" font-family=\"system-ui,sans-serif\" font-size=\"10.5\" font-weight=\"700\" fill=\"#0F172A\">{}</text>",
            xml_escape(&node.name)
        );
        if !dim_lbl.is_empty() {
            let _ = writeln!(
                svg,
                "  <text x=\"{lbl_x:.1}\" y=\"315\" text-anchor=\"middle\" font-family=\"ui-monospace,Consolas,monospace\" font-size=\"9.5\" fill=\"#334155\">{}</text>",
                xml_escape(dim_lbl)
            );
        }
        if node.params.total > 0 {
            let _ = writeln!(
                svg,
                "  <text x=\"{lbl_x:.1}\" y=\"329\" text-anchor=\"middle\" font-family=\"Georgia,serif\" font-size=\"9\" font-style=\"italic\" fill=\"#64748B\">{} params</text>",
                ModelGraph::format_count(node.params.total)
            );
        }
    }

    let summary = graph.summary();
    let cap = format!(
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
        "  <text x=\"{:.1}\" y=\"356\" text-anchor=\"middle\" font-family=\"Georgia,serif\" font-size=\"11.5\" fill=\"#0F172A\">{}</text>",
        total_w * 0.5,
        xml_escape(&cap)
    );

    svg.push_str("</svg>\n");
    svg
}

/// True symmetric U-Net visual illustration with descending encoder 3D slabs,
/// bottom bottleneck slab, ascending decoder slabs, and horizontal dashed skip arrows!
fn render_unet_atlas(graph: &ModelGraph) -> String {
    let mut svg = String::with_capacity(16_384);
    let enc: Vec<_> = graph
        .nodes
        .iter()
        .filter(|n| {
            n.group.as_ref().is_some_and(|g| {
                graph
                    .groups
                    .iter()
                    .any(|sg| &sg.id == g && sg.role.as_deref() == Some("encoder"))
            })
        })
        .collect();
    let bot: Vec<_> = graph
        .nodes
        .iter()
        .filter(|n| {
            n.group.as_ref().is_some_and(|g| {
                graph
                    .groups
                    .iter()
                    .any(|sg| &sg.id == g && sg.role.as_deref() == Some("bottleneck"))
            })
        })
        .collect();
    let dec: Vec<_> = graph
        .nodes
        .iter()
        .filter(|n| {
            n.group.as_ref().is_some_and(|g| {
                graph
                    .groups
                    .iter()
                    .any(|sg| &sg.id == g && sg.role.as_deref() == Some("decoder"))
            })
        })
        .collect();

    let mut inferred_unet = false;
    let (enc, bot, dec) = if enc.is_empty() || dec.is_empty() {
        // Conservative structural inference ONLY when spatial H strictly descends to a
        // unique minimum and ascends back up (never force a U-shape on ambiguous graphs).
        let spatial_hs: Vec<Option<usize>> = graph
            .nodes
            .iter()
            .map(|n| n.outputs.first().and_then(|t| t.shape.spatial_hw()).map(|(hh, _)| hh))
            .collect();
        let min_pos = spatial_hs
            .iter()
            .enumerate()
            .filter_map(|(i, h)| h.map(|v| (i, v)))
            .min_by_key(|&(_, v)| v);
        if let Some((b_idx, min_h)) = min_pos {
            let max_before = spatial_hs[..b_idx].iter().filter_map(|&h| h).max().unwrap_or(0);
            let max_after = spatial_hs[b_idx + 1..].iter().filter_map(|&h| h).max().unwrap_or(0);
            if max_before > min_h && max_after > min_h && b_idx > 0 && b_idx + 1 < graph.nodes.len() {
                inferred_unet = true;
                let e_nodes: Vec<_> = graph
                    .nodes[..b_idx]
                    .iter()
                    .filter(|n| !matches!(n.op, OpKind::Input | OpKind::Activation { .. }))
                    .collect();
                let b_nodes: Vec<_> = vec![&graph.nodes[b_idx]];
                let d_nodes: Vec<_> = graph
                    .nodes[b_idx + 1..]
                    .iter()
                    .filter(|n| !matches!(n.op, OpKind::Output | OpKind::Activation { .. } | OpKind::Concat { .. }))
                    .collect();
                (e_nodes, b_nodes, d_nodes)
            } else {
                (enc, bot, dec)
            }
        } else {
            (enc, bot, dec)
        }
    } else {
        (enc, bot, dec)
    };

    if enc.is_empty() || dec.is_empty() {
        // Fallback to horizontal atlas if neither tagged nor structurally unambiguous
        let mut g = graph.clone();
        g.family = ModelFamily::Cnn;
        return render_atlas_svg(&g);
    }

    let rows = enc.len().max(dec.len());
    let w = 820.0;
    let h = 150.0 + (rows + 1) as f64 * 126.0;
    let _ = writeln!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w:.0}\" height=\"{h:.0}\" viewBox=\"0 0 {w:.0} {h:.0}\">"
    );
    svg.push_str(
        "  <defs>\n\
         \x20   <marker id=\"u-arr\" viewBox=\"0 0 10 10\" refX=\"8.5\" refY=\"5\" markerWidth=\"6\" markerHeight=\"6\" orient=\"auto\">\n\
         \x20     <path d=\"M 0 1.4 L 9 5 L 0 8.6 z\" fill=\"#1E293B\"/>\n\
         \x20   </marker>\n\
         \x20   <marker id=\"u-skip\" viewBox=\"0 0 10 10\" refX=\"8.5\" refY=\"5\" markerWidth=\"6\" markerHeight=\"6\" orient=\"auto\">\n\
         \x20     <path d=\"M 0 1.4 L 9 5 L 0 8.6 z\" fill=\"#0F766E\"/>\n\
         \x20   </marker>\n\
         \x20 </defs>\n",
    );
    let _ = writeln!(svg, "  <rect width=\"{w:.0}\" height=\"{h:.0}\" fill=\"#FFFFFF\"/>");
    let _ = writeln!(
        svg,
        "  <text x=\"32\" y=\"34\" font-family=\"Georgia,serif\" font-size=\"18\" font-weight=\"700\" fill=\"#0F172A\">{}</text>",
        xml_escape(&graph.name)
    );
    let u_sub = if inferred_unet {
        "Inferred encoder-decoder stages from spatial H progression (verify skip semantics in detailed graph)"
    } else {
        "Symmetric encoder–decoder 3D feature maps with copy-and-concatenate skip paths"
    };
    let _ = writeln!(
        svg,
        "  <text x=\"32\" y=\"52\" font-family=\"Georgia,serif\" font-size=\"11\" font-style=\"italic\" fill=\"#475569\">{u_sub}</text>"
    );

    let left_x = 165.0;
    let right_x = 585.0;
    let mid_x = 375.0;
    let y0 = 128.0;
    let row_step = 118.0;

    // Encoder slabs descending left
    for (i, n) in enc.iter().enumerate() {
        let cy = y0 + i as f64 * row_step;
        let (t, sh, d, dim_lbl) = tensor_slab_dims(n);
        draw_cuboid(&mut svg, left_x - t * 0.5, cy, t, sh * 0.55, d * 0.7, NodeCategory::Convolution);
        let _ = writeln!(
            svg,
            "  <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-family=\"system-ui,sans-serif\" font-size=\"10.5\" font-weight=\"700\" fill=\"#0F172A\">{}</text>",
            left_x - t * 0.5 - 12.0,
            cy - 2.0,
            xml_escape(&n.name)
        );
        let _ = writeln!(
            svg,
            "  <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-family=\"ui-monospace,Consolas,monospace\" font-size=\"9.5\" fill=\"#475569\">{}</text>",
            left_x - t * 0.5 - 12.0,
            cy + 12.0,
            xml_escape(&dim_lbl)
        );
        if i + 1 < enc.len() {
            let _ = writeln!(
                svg,
                "  <line x1=\"{left_x:.1}\" y1=\"{:.1}\" x2=\"{left_x:.1}\" y2=\"{:.1}\" stroke=\"#B91C1C\" stroke-width=\"1.6\" marker-end=\"url(#u-arr)\"/>",
                cy + sh * 0.28 + 4.0,
                cy + row_step - sh * 0.28 - 8.0
            );
        }
    }

    // Bottleneck centered at bottom + L-shaped encoder->bottleneck->decoder connectors
    let bot_y = y0 + rows as f64 * row_step;
    let last_enc_y = y0 + (enc.len().saturating_sub(1)) as f64 * row_step;
    let _ = writeln!(
        svg,
        "  <path d=\"M {left_x:.1} {:.1} L {left_x:.1} {bot_y:.1} L {:.1} {bot_y:.1}\" fill=\"none\" stroke=\"#B91C1C\" stroke-width=\"1.6\" stroke-linejoin=\"round\" marker-end=\"url(#u-arr)\"/>",
        last_enc_y + 38.0,
        mid_x - 36.0
    );
    let _ = writeln!(
        svg,
        "  <path d=\"M {:.1} {bot_y:.1} L {right_x:.1} {bot_y:.1} L {right_x:.1} {:.1}\" fill=\"none\" stroke=\"#059669\" stroke-width=\"1.6\" stroke-linejoin=\"round\" marker-end=\"url(#u-arr)\"/>",
        mid_x + 42.0,
        last_enc_y + 38.0
    );
    if let Some(bn) = bot.first() {
        let (t, sh, d, dim_lbl) = tensor_slab_dims(bn);
        draw_cuboid(&mut svg, mid_x - t * 0.5, bot_y, t, sh * 0.45, d * 0.7, NodeCategory::Pooling);
        let _ = writeln!(
            svg,
            "  <text x=\"{mid_x:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"system-ui,sans-serif\" font-size=\"10.5\" font-weight=\"700\" fill=\"#0F172A\">{}</text>",
            bot_y + sh * 0.25 + 16.0,
            xml_escape(&bn.name)
        );
        let _ = writeln!(
            svg,
            "  <text x=\"{mid_x:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"ui-monospace,Consolas,monospace\" font-size=\"9.5\" fill=\"#475569\">{}</text>",
            bot_y + sh * 0.25 + 30.0,
            xml_escape(&dim_lbl)
        );
    }

    // Decoder slabs ascending right + horizontal dashed skip copy-and-crop arrows!
    for (i, n) in dec.iter().enumerate() {
        let rev = dec.len().saturating_sub(1 + i);
        let cy = y0 + rev as f64 * row_step;
        let (t, sh, d, dim_lbl) = tensor_slab_dims(n);
        draw_cuboid(&mut svg, right_x - t * 0.5, cy, t, sh * 0.55, d * 0.7, NodeCategory::Linear);
        let _ = writeln!(
            svg,
            "  <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"start\" font-family=\"system-ui,sans-serif\" font-size=\"10.5\" font-weight=\"700\" fill=\"#0F172A\">{}</text>",
            right_x + t * 0.5 + d * 0.5 + 10.0,
            cy - 2.0,
            xml_escape(&n.name)
        );
        let _ = writeln!(
            svg,
            "  <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"start\" font-family=\"ui-monospace,Consolas,monospace\" font-size=\"9.5\" fill=\"#475569\">{}</text>",
            right_x + t * 0.5 + d * 0.5 + 10.0,
            cy + 12.0,
            xml_escape(&dim_lbl)
        );
        // Horizontal copy-and-concat arrows ONLY for explicitly tagged encoder/decoder groups.
        // For inferred U-Net stages, skip arrows are drawn strictly from real IR edges below
        // (never invented purely from matching vertical row index!).
        if !inferred_unet && rev < enc.len() {
            let _ = writeln!(
                svg,
                "  <line x1=\"{:.1}\" y1=\"{cy:.1}\" x2=\"{:.1}\" y2=\"{cy:.1}\" stroke=\"#0F766E\" stroke-width=\"1.45\" stroke-dasharray=\"6,4\" marker-end=\"url(#u-skip)\"/>",
                left_x + 48.0,
                right_x - 48.0
            );
            let _ = writeln!(
                svg,
                "  <text x=\"{mid_x:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"Georgia,serif\" font-size=\"9.5\" font-style=\"italic\" fill=\"#0F766E\">copy &amp; concat</text>",
                cy - 7.0
            );
        }
        if i + 1 < dec.len() {
            let _ = writeln!(
                svg,
                "  <line x1=\"{right_x:.1}\" y1=\"{:.1}\" x2=\"{right_x:.1}\" y2=\"{:.1}\" stroke=\"#059669\" stroke-width=\"1.6\" marker-end=\"url(#u-arr)\"/>",
                cy - sh * 0.28 - 8.0,
                cy - row_step + sh * 0.28 + 6.0
            );
        }
    }

    if inferred_unet {
        // Draw ONLY real encoder -> decoder edges present in graph.edges (zero fabricated skips)
        let enc_y_map: std::collections::BTreeMap<&str, f64> = enc
            .iter()
            .enumerate()
            .map(|(i, n)| (n.id.as_str(), y0 + i as f64 * row_step))
            .collect();
        let dec_y_map: std::collections::BTreeMap<&str, f64> = dec
            .iter()
            .enumerate()
            .map(|(i, n)| {
                let rev = dec.len().saturating_sub(1 + i);
                (n.id.as_str(), y0 + rev as f64 * row_step)
            })
            .collect();
        for edge in &graph.edges {
            if let (Some(&sy), Some(&dy)) =
                (enc_y_map.get(edge.source.as_str()), dec_y_map.get(edge.target.as_str()))
            {
                let _ = writeln!(
                    svg,
                    "  <line x1=\"{:.1}\" y1=\"{sy:.1}\" x2=\"{:.1}\" y2=\"{dy:.1}\" stroke=\"#0F766E\" stroke-width=\"1.45\" stroke-dasharray=\"6,4\" marker-end=\"url(#u-skip)\"/>",
                    left_x + 48.0,
                    right_x - 48.0
                );
                let lbl = edge.label.as_deref().unwrap_or("skip");
                let _ = writeln!(
                    svg,
                    "  <text x=\"{mid_x:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"Georgia,serif\" font-size=\"9\" font-style=\"italic\" fill=\"#0F766E\">{}</text>",
                    (sy + dy) * 0.5 - 6.0,
                    xml_escape(lbl)
                );
            }
        }
    }

    let _ = writeln!(
        svg,
        "  <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"Georgia,serif\" font-size=\"11.5\" fill=\"#0F172A\">Figure 1: {} (Ronneberger et al. U-Net visual grammar).</text>",
        w * 0.5,
        h - 18.0,
        xml_escape(&graph.name)
    );
    svg.push_str("</svg>\n");
    svg
}
