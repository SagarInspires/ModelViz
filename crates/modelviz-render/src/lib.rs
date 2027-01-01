//! Publication-grade SVG, interactive HTML, and comparative rendering engine.

#![forbid(unsafe_code)]

pub mod atlas;
pub mod compare;
pub mod html;
pub mod paper;
pub mod svg;
pub mod theme;

pub use atlas::render_atlas_svg;
pub use compare::render_comparison_svg;
pub use html::render_html;
pub use paper::render_paper_svg;
pub use svg::{render_svg, render_svg_with_layout, xml_escape, RenderOptions};
pub use theme::{Theme, VisualStyle};

#[cfg(test)]
mod tests {
    use super::*;
    use modelviz_core::{EdgeKind, ModelEdge, ModelFamily, ModelGraph, ModelNode, OpKind};

    fn sample_graph() -> ModelGraph {
        let mut g = ModelGraph::new("SampleNet", ModelFamily::Cnn);
        assert!(g.add_node(ModelNode::new("in", "Input", OpKind::Input)).is_ok());
        assert!(g.add_node(ModelNode::new("c1", "Conv1", OpKind::Conv2d { kernel: (3, 3), stride: (1, 1), padding: (1, 1) })).is_ok());
        assert!(g.add_node(ModelNode::new("out", "Output", OpKind::Output)).is_ok());
        assert!(g.add_edge(ModelEdge::new("e1", "in", "c1", EdgeKind::DataFlow)).is_ok());
        assert!(g.add_edge(ModelEdge::new("e2", "c1", "out", EdgeKind::DataFlow)).is_ok());
        g
    }

    #[test]
    fn renders_all_styles_valid_svg_and_html() {
        let g = sample_graph();
        for style in [
            VisualStyle::Modern,
            VisualStyle::Scientific,
            VisualStyle::Technical,
        ] {
            let svg = render_svg(
                &g,
                RenderOptions {
                    style,
                    ..RenderOptions::default()
                },
            );
            assert!(svg.starts_with("<svg "));
            assert!(svg.contains("SampleNet"));
            assert!(svg.ends_with("</svg>\n"));
        }

        let html = render_html(&g, VisualStyle::Modern);
        assert!(html.contains("<!DOCTYPE html>"));
        assert!(html.contains("SampleNet"));
        assert!(html.contains("Node Inspector"));
        assert!(html.contains("Content-Security-Policy"));
    }

    #[test]
    fn escapes_xss_payloads_in_svg_and_html() {
        let mut g = ModelGraph::new("<script>alert(1)</script>", ModelFamily::Generic);
        assert!(g
            .add_node(ModelNode::new(
                "n1",
                "</script><img src=x onerror=alert(2)>",
                OpKind::Custom {
                    name: "evil\"onclick=\"alert(3)".to_string(),
                },
            ))
            .is_ok());

        let svg = render_svg(&g, RenderOptions::default());
        assert!(!svg.contains("<script>"));
        assert!(!svg.contains("<img src=x"));
        assert!(svg.contains("&lt;script&gt;"));

        let html = render_html(&g, VisualStyle::Modern);
        assert!(!html.contains("</script><img"));
        assert!(!html.contains("innerHTML"));
        assert!(html.contains("\\u003c/script\\u003e"));
    }
}
