//! Publication-grade SVG generator for [`ModelGraph`].

use std::fmt::Write as _;

use modelviz_core::{validate_graph, EdgeKind, ModelGraph, OpKind};
use modelviz_layout::{compute_layout, LayoutConfig, NodeGlyph, PositionedNode, SceneLayout};

use crate::theme::{Theme, VisualStyle};

/// Rendering configuration controlling annotations and visual style.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderOptions {
    /// Visual style preset (`scientific`, `technical`, `modern`).
    pub style: VisualStyle,
    /// Show tensor shapes inside nodes and on edges.
    pub show_shapes: bool,
    /// Show parameter counts on parameterized nodes.
    pub show_params: bool,
    /// Show category legend footer.
    pub show_legend: bool,
    /// Show header banner with model KPI summary.
    pub show_header: bool,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            style: VisualStyle::Modern,
            show_shapes: true,
            show_params: true,
            show_legend: true,
            show_header: true,
        }
    }
}

/// Escapes XML/SVG text safely.
#[must_use]
pub fn xml_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 8);
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c => out.push(c),
        }
    }
    out
}

/// Renders a [`ModelGraph`] into a standalone publication-quality SVG document.
#[must_use]
pub fn render_svg(graph: &ModelGraph, opts: RenderOptions) -> String {
    if opts.style == VisualStyle::Atlas {
        return crate::atlas::render_atlas_svg(graph);
    }
    if opts.style == VisualStyle::Paper {
        return crate::paper::render_paper_svg(graph);
    }
    let layout = compute_layout(graph, LayoutConfig::default());
    render_svg_with_layout(graph, &layout, opts)
}

/// Renders a [`ModelGraph`] using a precomputed [`SceneLayout`].
#[must_use]
pub fn render_svg_with_layout(
    graph: &ModelGraph,
    layout: &SceneLayout,
    opts: RenderOptions,
) -> String {
    let theme = Theme::for_style(opts.style);
    let summary = graph.summary();
    let validation = validate_graph(graph);

    let header_h = if opts.show_header { 86.0 } else { 0.0 };
    let footer_h = if opts.show_legend { 62.0 } else { 22.0 };
    let total_w = layout.width.max(760.0);
    let total_h = layout.height + header_h + footer_h;

    let mut svg = String::with_capacity(16_384);
    let _ = writeln!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{total_w:.0}\" height=\"{total_h:.0}\" viewBox=\"0 0 {total_w:.1} {total_h:.1}\" role=\"img\" aria-label=\"{}\">",
        xml_escape(&graph.name)
    );

    // Definitions: markers, shadows, optional dot grid pattern
    svg.push_str("  <defs>\n");
    if theme.use_depth_fx {
        svg.push_str(
            "    <filter id=\"cardShadow\" x=\"-12%\" y=\"-12%\" width=\"128%\" height=\"132%\">\n\
             \x20     <feDropShadow dx=\"0\" dy=\"4\" stdDeviation=\"5\" flood-color=\"#020617\" flood-opacity=\"0.52\"/>\n\
             \x20   </filter>\n",
        );
    }
    if let Some(dot) = theme.grid_dot {
        let _ = writeln!(
            svg,
            "    <pattern id=\"bgGrid\" width=\"24\" height=\"24\" patternUnits=\"userSpaceOnUse\">\n      <circle cx=\"1\" cy=\"1\" r=\"1\" fill=\"{dot}\"/>\n    </pattern>"
        );
    }

    // Arrowhead markers per edge kind
    let edge_kinds = [
        EdgeKind::DataFlow,
        EdgeKind::ResidualSkip,
        EdgeKind::SkipConcat,
        EdgeKind::AttentionMap,
        EdgeKind::RecurrentState,
        EdgeKind::MessagePassing,
        EdgeKind::EnsembleVote,
        EdgeKind::ControlFlow,
    ];
    for kind in edge_kinds {
        let (color, _, _) = theme.edge_style(kind);
        let _ = writeln!(
            svg,
            "    <marker id=\"arrow-{}\" viewBox=\"0 0 10 10\" refX=\"8.5\" refY=\"5\" markerWidth=\"6.5\" markerHeight=\"6.5\" orient=\"auto-start-reverse\">\n      <path d=\"M 0 1.2 L 9 5 L 0 8.8 z\" fill=\"{color}\"/>\n    </marker>",
            kind.label()
        );
    }
    svg.push_str("  </defs>\n");

    // Background
    let _ = writeln!(
        svg,
        "  <rect width=\"{total_w:.1}\" height=\"{total_h:.1}\" fill=\"{}\"/>",
        theme.bg
    );
    if theme.grid_dot.is_some() {
        let _ = writeln!(
            svg,
            "  <rect y=\"{header_h:.1}\" width=\"{total_w:.1}\" height=\"{:.1}\" fill=\"url(#bgGrid)\"/>",
            layout.height
        );
    }

    // Header banner
    if opts.show_header {
        let _ = writeln!(
            svg,
            "  <rect width=\"{total_w:.1}\" height=\"{header_h:.1}\" fill=\"{}\"/>",
            theme.surface
        );
        let _ = writeln!(
            svg,
            "  <line x1=\"0\" y1=\"{header_h:.1}\" x2=\"{total_w:.1}\" y2=\"{header_h:.1}\" stroke=\"{}\" stroke-width=\"1\"/>",
            theme.border
        );
        let _ = writeln!(
            svg,
            "  <text x=\"28\" y=\"34\" font-family=\"{}\" font-size=\"20\" font-weight=\"700\" fill=\"{}\">{}</text>",
            theme.font_title,
            theme.text_primary,
            xml_escape(&graph.name)
        );
        let subtitle = if graph.description.is_empty() {
            format!("{} · Style: {}", graph.family.display_name(), opts.style.label())
        } else {
            format!("{} · {}", graph.family.display_name(), graph.description)
        };
        let _ = writeln!(
            svg,
            "  <text x=\"28\" y=\"56\" font-family=\"{}\" font-size=\"12\" fill=\"{}\">{}</text>",
            theme.font_body,
            theme.text_secondary,
            xml_escape(&subtitle)
        );

        // Right-aligned KPI chips
        let chips = [
            ("NODES", summary.node_count.to_string()),
            ("PARAMS", ModelGraph::format_count(summary.total_params)),
            (
                "FLOPS",
                if summary.total_flops > 0 {
                    ModelGraph::format_count(summary.total_flops)
                } else {
                    "—".to_string()
                },
            ),
            (
                "VERIFIED",
                format!("{:.0}%", validation.verified_coverage_pct),
            ),
        ];
        let chip_w = 88.0;
        let chip_gap = 10.0;
        let mut cx = total_w - 28.0 - (chips.len() as f64 * chip_w + (chips.len() - 1) as f64 * chip_gap);
        for (lbl, val) in chips {
            let _ = writeln!(
                svg,
                "  <rect x=\"{cx:.1}\" y=\"18\" width=\"{chip_w:.1}\" height=\"48\" rx=\"7\" fill=\"{}\" stroke=\"{}\" stroke-width=\"1\"/>",
                theme.card_fill, theme.border
            );
            let _ = writeln!(
                svg,
                "  <text x=\"{:.1}\" y=\"35\" text-anchor=\"middle\" font-family=\"{}\" font-size=\"9\" font-weight=\"600\" letter-spacing=\"0.6\" fill=\"{}\">{lbl}</text>",
                cx + chip_w * 0.5,
                theme.font_body,
                theme.text_secondary
            );
            let _ = writeln!(
                svg,
                "  <text x=\"{:.1}\" y=\"55\" text-anchor=\"middle\" font-family=\"{}\" font-size=\"14\" font-weight=\"700\" fill=\"{}\">{}</text>",
                cx + chip_w * 0.5,
                theme.font_mono,
                theme.text_primary,
                xml_escape(&val)
            );
            cx += chip_w + chip_gap;
        }
    }

    // Center diagram horizontally if canvas is narrower than header min-width
    let offset_x = (total_w - layout.width) * 0.5;
    let _ = writeln!(
        svg,
        "  <g transform=\"translate({offset_x:.1}, {header_h:.1})\">"
    );

    // 1. Hierarchical group containers
    for group in &layout.groups {
        let _ = writeln!(
            svg,
            "    <rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" rx=\"10\" fill=\"{}\" stroke=\"{}\" stroke-width=\"1.2\" stroke-dasharray=\"5,4\"/>",
            group.x, group.y, group.width, group.height, theme.group_fill, theme.group_stroke
        );
        let _ = writeln!(
            svg,
            "    <text x=\"{:.1}\" y=\"{:.1}\" font-family=\"{}\" font-size=\"11\" font-weight=\"600\" fill=\"{}\">{}</text>",
            group.x + 12.0,
            group.y + 15.0,
            theme.font_body,
            theme.text_secondary,
            xml_escape(&group.label)
        );
    }

    // 2. Routed edges (behind nodes)
    for edge in &layout.edges {
        let (color, width, dash) = theme.edge_style(edge.kind);
        let dash_attr = if dash.is_empty() {
            String::new()
        } else {
            format!(" stroke-dasharray=\"{dash}\"")
        };
        let _ = writeln!(
            svg,
            "    <path d=\"M {:.1} {:.1} C {:.1} {:.1}, {:.1} {:.1}, {:.1} {:.1}\" fill=\"none\" stroke=\"{color}\" stroke-width=\"{width:.1}\"{dash_attr} marker-end=\"url(#arrow-{})\"/>",
            edge.start.0,
            edge.start.1,
            edge.ctrl1.0,
            edge.ctrl1.1,
            edge.ctrl2.0,
            edge.ctrl2.1,
            edge.end.0,
            edge.end.1,
            edge.kind.label()
        );
        if opts.show_shapes {
            if let Some(((lx, ly), ref text)) = edge.label {
                let _ = writeln!(
                    svg,
                    "    <text x=\"{lx:.1}\" y=\"{ly:.1}\" text-anchor=\"middle\" font-family=\"{}\" font-size=\"9.5\" fill=\"{}\">{}</text>",
                    theme.font_mono,
                    theme.text_secondary,
                    xml_escape(text)
                );
            }
        }
    }

    // 3. Nodes with family-aware visual glyphs
    for pn in &layout.nodes {
        if let Some(node) = graph.node(&pn.id) {
            render_node(&mut svg, pn, node, &theme, opts);
        }
    }

    svg.push_str("  </g>\n");

    // Legend & provenance footer
    let fy = header_h + layout.height;
    let _ = writeln!(
        svg,
        "  <line x1=\"0\" y1=\"{fy:.1}\" x2=\"{total_w:.1}\" y2=\"{fy:.1}\" stroke=\"{}\" stroke-width=\"1\"/>",
        theme.border
    );
    if opts.show_legend {
        let _ = writeln!(
            svg,
            "  <rect y=\"{fy:.1}\" width=\"{total_w:.1}\" height=\"{footer_h:.1}\" fill=\"{}\"/>",
            theme.surface
        );
        let mut lx = 28.0;
        let ly = fy + 24.0;
        for cat in graph.categories() {
            let (accent, soft) = theme.category_colors(cat);
            let _ = writeln!(
                svg,
                "  <rect x=\"{lx:.1}\" y=\"{:.1}\" width=\"11\" height=\"11\" rx=\"2.5\" fill=\"{soft}\" stroke=\"{accent}\" stroke-width=\"1.4\"/>",
                ly - 9.0
            );
            let label = cat.label();
            let _ = writeln!(
                svg,
                "  <text x=\"{:.1}\" y=\"{ly:.1}\" font-family=\"{}\" font-size=\"10.5\" fill=\"{}\">{}</text>",
                lx + 16.0,
                theme.font_body,
                theme.text_secondary,
                xml_escape(label)
            );
            lx += 28.0 + label.len() as f64 * 6.2;
            if lx > total_w - 220.0 {
                break;
            }
        }
        let _ = writeln!(
            svg,
            "  <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-family=\"{}\" font-size=\"10\" fill=\"{}\">Generated by ModelViz v{} · {} ({})</text>",
            total_w - 28.0,
            fy + 46.0,
            theme.font_mono,
            theme.text_secondary,
            env!("CARGO_PKG_VERSION"),
            xml_escape(&graph.provenance.framework),
            xml_escape(&graph.provenance.extraction_mode)
        );
    }

    svg.push_str("</svg>\n");
    svg
}

fn render_node(
    svg: &mut String,
    pn: &PositionedNode,
    node: &modelviz_core::ModelNode,
    theme: &Theme,
    opts: RenderOptions,
) {
    let (accent, soft) = theme.category_colors(node.category());
    let filter_attr = if theme.use_depth_fx {
        " filter=\"url(#cardShadow)\""
    } else {
        ""
    };

    let _ = writeln!(
        svg,
        "    <g class=\"mv-node\" data-node-id=\"{}\" style=\"cursor:pointer\">",
        xml_escape(&node.id.0)
    );

    match pn.glyph {
        NodeGlyph::MergeSymbol => {
            let r = pn.width.min(pn.height) * 0.48;
            let _ = writeln!(
                svg,
                "      <circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"{r:.1}\" fill=\"{soft}\" stroke=\"{accent}\" stroke-width=\"2\"{filter_attr}/>",
                pn.cx(),
                pn.cy()
            );
            let sym = match node.op {
                OpKind::Add => "+",
                OpKind::Concat { .. } => "‖",
                _ => "○",
            };
            let _ = writeln!(
                svg,
                "      <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"{}\" font-size=\"22\" font-weight=\"700\" fill=\"{}\">{sym}</text>",
                pn.cx(),
                pn.cy() + 7.5,
                theme.font_body,
                accent
            );
        }
        NodeGlyph::IoPill => {
            let r = pn.height * 0.5;
            let _ = writeln!(
                svg,
                "      <rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" rx=\"{r:.1}\" fill=\"{soft}\" stroke=\"{accent}\" stroke-width=\"1.8\"{filter_attr}/>",
                pn.x, pn.y, pn.width, pn.height
            );
            let _ = writeln!(
                svg,
                "      <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"{}\" font-size=\"12\" font-weight=\"700\" fill=\"{}\">{}</text>",
                pn.cx(),
                pn.y + 24.0,
                theme.font_body,
                theme.text_primary,
                xml_escape(&node.name)
            );
            if opts.show_shapes {
                if let Some(shape) = node
                    .outputs
                    .first()
                    .or_else(|| node.inputs.first())
                    .map(|t| t.shape.compact_label())
                {
                    let _ = writeln!(
                        svg,
                        "      <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"{}\" font-size=\"10\" fill=\"{}\">{}</text>",
                        pn.cx(),
                        pn.y + 41.0,
                        theme.font_mono,
                        theme.text_secondary,
                        xml_escape(&shape)
                    );
                }
            }
        }
        _ => {
            // 3D-inspired stacked layers behind convolution blocks in Modern style
            if theme.use_depth_fx && pn.glyph == NodeGlyph::FeatureMapBlock {
                let depth_layers = (pn.depth_ratio * 3.0).round().clamp(1.0, 3.0) as usize;
                for d in (1..=depth_layers).rev() {
                    let dx = d as f64 * 4.5;
                    let dy = -(d as f64 * 4.0);
                    let _ = writeln!(
                        svg,
                        "      <rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" rx=\"{}\" fill=\"{soft}\" stroke=\"{accent}\" stroke-opacity=\"0.55\" stroke-width=\"1.1\"/>",
                        pn.x + dx,
                        pn.y + dy,
                        pn.width,
                        pn.height,
                        theme.card_radius
                    );
                }
            }

            // Main card
            let _ = writeln!(
                svg,
                "      <rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" rx=\"{}\" fill=\"{}\" stroke=\"{accent}\" stroke-width=\"1.6\"{filter_attr}/>",
                pn.x, pn.y, pn.width, pn.height, theme.card_radius, theme.card_fill
            );

            // Top accent header band
            let band_h = 22.0;
            let _ = writeln!(
                svg,
                "      <rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{band_h:.1}\" rx=\"{}\" fill=\"{soft}\"/>",
                pn.x + 1.0,
                pn.y + 1.0,
                pn.width - 2.0,
                (theme.card_radius - 1.0).max(2.0)
            );
            let _ = writeln!(
                svg,
                "      <text x=\"{:.1}\" y=\"{:.1}\" font-family=\"{}\" font-size=\"11\" font-weight=\"700\" fill=\"{}\">{}</text>",
                pn.x + 9.0,
                pn.y + 15.5,
                theme.font_body,
                theme.text_primary,
                xml_escape(&node.name)
            );

            // Optional specialized glyph accent inside card
            match pn.glyph {
                NodeGlyph::AttentionBlock => {
                    for h in 0..4 {
                        let bx = pn.right() - 34.0 + h as f64 * 7.0;
                        let _ = writeln!(
                            svg,
                            "      <rect x=\"{bx:.1}\" y=\"{:.1}\" width=\"4.5\" height=\"10\" rx=\"1\" fill=\"{accent}\" opacity=\"{:.2}\"/>",
                            pn.y + 7.0,
                            0.45 + h as f64 * 0.16
                        );
                    }
                }
                NodeGlyph::TreeCard => {
                    let tx = pn.right() - 18.0;
                    let ty = pn.y + 7.0;
                    let _ = writeln!(
                        svg,
                        "      <path d=\"M {tx:.1} {ty:.1} L {:.1} {:.1} M {tx:.1} {ty:.1} L {:.1} {:.1}\" stroke=\"{accent}\" stroke-width=\"1.4\"/>",
                        tx - 6.0,
                        ty + 9.0,
                        tx + 6.0,
                        ty + 9.0
                    );
                    let _ = writeln!(
                        svg,
                        "      <circle cx=\"{tx:.1}\" cy=\"{ty:.1}\" r=\"2\" fill=\"{accent}\"/><circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"2\" fill=\"{accent}\"/><circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"2\" fill=\"{accent}\"/>",
                        tx - 6.0,
                        ty + 9.0,
                        tx + 6.0,
                        ty + 9.0
                    );
                }
                NodeGlyph::GraphCluster => {
                    let gx = pn.right() - 18.0;
                    let gy = pn.y + 11.5;
                    let _ = writeln!(
                        svg,
                        "      <path d=\"M {:.1} {:.1} L {:.1} {:.1} L {:.1} {:.1} Z\" fill=\"none\" stroke=\"{accent}\" stroke-width=\"1.2\"/>",
                        gx - 6.0,
                        gy + 3.0,
                        gx,
                        gy - 4.0,
                        gx + 6.0,
                        gy + 3.0
                    );
                    let _ = writeln!(
                        svg,
                        "      <circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"2\" fill=\"{accent}\"/><circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"2\" fill=\"{accent}\"/><circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"2\" fill=\"{accent}\"/>",
                        gx - 6.0,
                        gy + 3.0,
                        gx,
                        gy - 4.0,
                        gx + 6.0,
                        gy + 3.0
                    );
                }
                _ => {}
            }

            // Operation signature line
            let _ = writeln!(
                svg,
                "      <text x=\"{:.1}\" y=\"{:.1}\" font-family=\"{}\" font-size=\"10.5\" fill=\"{}\">{}</text>",
                pn.x + 9.0,
                pn.y + 39.0,
                theme.font_mono,
                theme.text_primary,
                xml_escape(&node.op.signature())
            );

            // Shape + parameter summary line
            let mut meta_parts = Vec::new();
            if opts.show_shapes {
                if let Some(out) = node.outputs.first() {
                    meta_parts.push(out.shape.compact_label());
                }
            }
            if opts.show_params && node.params.total > 0 {
                meta_parts.push(format!("{} params", ModelGraph::format_count(node.params.total)));
            }
            if !meta_parts.is_empty() && pn.height >= 68.0 {
                let _ = writeln!(
                    svg,
                    "      <text x=\"{:.1}\" y=\"{:.1}\" font-family=\"{}\" font-size=\"9.5\" fill=\"{}\">{}</text>",
                    pn.x + 9.0,
                    pn.y + 56.0,
                    theme.font_mono,
                    theme.text_secondary,
                    xml_escape(&meta_parts.join(" · "))
                );
            }
        }
    }

    svg.push_str("    </g>\n");
}
