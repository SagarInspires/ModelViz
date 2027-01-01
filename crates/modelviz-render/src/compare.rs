//! Side-by-side comparative SVG generator for two ML/DL models.

use std::fmt::Write as _;

use modelviz_core::{validate_graph, ModelGraph};

use crate::svg::xml_escape;
use crate::theme::{Theme, VisualStyle};

/// Generates a publication-quality side-by-side comparison figure for two models.
#[must_use]
pub fn render_comparison_svg(a: &ModelGraph, b: &ModelGraph, style: VisualStyle) -> String {
    let theme = Theme::for_style(style);
    let sa = a.summary();
    let sb = b.summary();
    let va = validate_graph(a);
    let vb = validate_graph(b);

    let w = 880.0;
    let h = 420.0;
    let mut svg = String::with_capacity(6144);
    let _ = writeln!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w:.0}\" height=\"{h:.0}\" viewBox=\"0 0 {w:.0} {h:.0}\">"
    );
    let _ = writeln!(
        svg,
        "  <rect width=\"{w:.0}\" height=\"{h:.0}\" fill=\"{}\"/>",
        theme.bg
    );
    let _ = writeln!(
        svg,
        "  <text x=\"36\" y=\"42\" font-family=\"{}\" font-size=\"22\" font-weight=\"700\" fill=\"{}\">Architecture Comparison: {} vs {}</text>",
        theme.font_title,
        theme.text_primary,
        xml_escape(&a.name),
        xml_escape(&b.name)
    );
    let _ = writeln!(
        svg,
        "  <text x=\"36\" y=\"64\" font-family=\"{}\" font-size=\"12\" fill=\"{}\">Structural complexity, parameter footprint, compute FLOPs, and IR verification coverage</text>",
        theme.font_body, theme.text_secondary
    );

    let (color_a, _) = theme.category_colors(modelviz_core::NodeCategory::Convolution);
    let (color_b, _) = theme.category_colors(modelviz_core::NodeCategory::Attention);

    let metrics: [(&str, f64, String, f64, String); 4] = [
        (
            "Graph Nodes",
            sa.node_count as f64,
            sa.node_count.to_string(),
            sb.node_count as f64,
            sb.node_count.to_string(),
        ),
        (
            "Total Parameters",
            sa.total_params as f64,
            ModelGraph::format_count(sa.total_params),
            sb.total_params as f64,
            ModelGraph::format_count(sb.total_params),
        ),
        (
            "Estimated FLOPs",
            sa.total_flops as f64,
            ModelGraph::format_count(sa.total_flops),
            sb.total_flops as f64,
            ModelGraph::format_count(sb.total_flops),
        ),
        (
            "Verified Coverage %",
            va.verified_coverage_pct,
            format!("{:.1}%", va.verified_coverage_pct),
            vb.verified_coverage_pct,
            format!("{:.1}%", vb.verified_coverage_pct),
        ),
    ];

    let bar_x = 220.0;
    let max_bar_w = 520.0;
    let mut y = 114.0;
    for (label, va_raw, va_txt, vb_raw, vb_txt) in metrics {
        let max_v = va_raw.max(vb_raw).max(1.0);
        let wa = (va_raw / max_v) * max_bar_w;
        let wb = (vb_raw / max_v) * max_bar_w;

        let _ = writeln!(
            svg,
            "  <text x=\"36\" y=\"{:.1}\" font-family=\"{}\" font-size=\"13\" font-weight=\"600\" fill=\"{}\">{label}</text>",
            y + 20.0,
            theme.font_body,
            theme.text_primary
        );
        // Bar A
        let _ = writeln!(
            svg,
            "  <rect x=\"{bar_x:.1}\" y=\"{y:.1}\" width=\"{wa:.1}\" height=\"18\" rx=\"4\" fill=\"{color_a}\"/>"
        );
        let _ = writeln!(
            svg,
            "  <text x=\"{:.1}\" y=\"{:.1}\" font-family=\"{}\" font-size=\"11.5\" fill=\"{}\">{va_txt}</text>",
            bar_x + wa + 10.0,
            y + 13.5,
            theme.font_mono,
            theme.text_primary
        );
        // Bar B
        let _ = writeln!(
            svg,
            "  <rect x=\"{bar_x:.1}\" y=\"{:.1}\" width=\"{wb:.1}\" height=\"18\" rx=\"4\" fill=\"{color_b}\"/>",
            y + 24.0
        );
        let _ = writeln!(
            svg,
            "  <text x=\"{:.1}\" y=\"{:.1}\" font-family=\"{}\" font-size=\"11.5\" fill=\"{}\">{vb_txt}</text>",
            bar_x + wb + 10.0,
            y + 37.5,
            theme.font_mono,
            theme.text_primary
        );
        y += 68.0;
    }

    // Legend
    let _ = writeln!(
        svg,
        "  <rect x=\"36\" y=\"382\" width=\"12\" height=\"12\" rx=\"3\" fill=\"{color_a}\"/>"
    );
    let _ = writeln!(
        svg,
        "  <text x=\"54\" y=\"392\" font-family=\"{}\" font-size=\"12\" font-weight=\"600\" fill=\"{}\">{}</text>",
        theme.font_body,
        theme.text_primary,
        xml_escape(&a.name)
    );
    let _ = writeln!(
        svg,
        "  <rect x=\"260\" y=\"382\" width=\"12\" height=\"12\" rx=\"3\" fill=\"{color_b}\"/>"
    );
    let _ = writeln!(
        svg,
        "  <text x=\"278\" y=\"392\" font-family=\"{}\" font-size=\"12\" font-weight=\"600\" fill=\"{}\">{}</text>",
        theme.font_body,
        theme.text_primary,
        xml_escape(&b.name)
    );
    svg.push_str("</svg>\n");
    svg
}
