//! Universal framework-independent Intermediate Representation (IR) for ModelViz.
//!
//! `modelviz-core` defines strongly typed nodes, edges, tensor specs, hierarchical
//! subgraphs, provenance metadata, validation rules, and deterministic JSON export.

#![forbid(unsafe_code)]

pub mod edge;
pub mod error;
pub mod ids;
pub mod ir;
pub mod json;
pub mod json_parse;
pub mod node;
pub mod tensor;
pub mod validate;

pub use edge::{EdgeKind, ModelEdge};
pub use error::ModelVizError;
pub use ids::{EdgeId, GroupId, NodeId};
pub use ir::{GraphSummary, ModelFamily, ModelGraph, Provenance, Subgraph};
pub use json::{graph_to_json, json_escape, validation_to_json};
pub use json_parse::graph_from_json;
pub use node::{
    CoverageStatus, ExecutionStats, ModelNode, NodeCategory, OpKind, ParameterStats,
};
pub use tensor::{DType, Dim, TensorShape, TensorSpec};
pub use validate::{validate_graph, ValidationIssue, ValidationReport, ValidationSeverity};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_and_validates_simple_graph() {
        let mut g = ModelGraph::new("TinyMLP", ModelFamily::Generic);
        let input = ModelNode::new("in", "Input", OpKind::Input).with_output(TensorSpec::new(
            "x",
            TensorShape::from_static(&[1, 16]),
            DType::F32,
        ));
        let fc = ModelNode::new(
            "fc1",
            "Dense",
            OpKind::Linear {
                in_features: 16,
                out_features: 8,
            },
        )
        .with_params(ParameterStats::trainable(16 * 8 + 8));
        let out = ModelNode::new("out", "Output", OpKind::Output);

        assert!(g.add_node(input).is_ok());
        assert!(g.add_node(fc).is_ok());
        assert!(g.add_node(out).is_ok());
        assert!(g.add_edge(ModelEdge::new("e1", "in", "fc1", EdgeKind::DataFlow)).is_ok());
        assert!(g.add_edge(ModelEdge::new("e2", "fc1", "out", EdgeKind::DataFlow)).is_ok());
        g.inputs.push(NodeId::new("in"));
        g.outputs.push(NodeId::new("out"));

        let report = validate_graph(&g);
        assert!(report.is_valid);
        assert_eq!(report.count(ValidationSeverity::Error), 0);
        assert!((report.verified_coverage_pct - 100.0).abs() < f64::EPSILON);

        let summary = g.summary();
        assert_eq!(summary.total_params, 136);
        assert_eq!(summary.trainable_params, 136);

        let json = graph_to_json(&g);
        assert!(json.contains("\"name\": \"TinyMLP\""));
        assert!(json.contains("Linear 16→8"));
    }

    #[test]
    fn rejects_unexpected_cycle_but_allows_recurrent_cycle() {
        let mut g = ModelGraph::new("CycleTest", ModelFamily::Rnn);
        assert!(g.add_node(ModelNode::new("a", "A", OpKind::RecurrentCell { variant: "GRU".to_string() })).is_ok());
        assert!(g.add_node(ModelNode::new("b", "B", OpKind::Activation { name: "Tanh".to_string() })).is_ok());
        assert!(g.add_edge(ModelEdge::new("e1", "a", "b", EdgeKind::DataFlow)).is_ok());
        assert!(g.add_edge(ModelEdge::new("e2", "b", "a", EdgeKind::RecurrentState)).is_ok());
        assert!(validate_graph(&g).is_valid);

        assert!(g.add_edge(ModelEdge::new("e3", "b", "a", EdgeKind::DataFlow)).is_ok());
        let report = validate_graph(&g);
        assert!(!report.is_valid);
        assert!(report.issues.iter().any(|i| i.code == "UNEXPECTED_CYCLE"));
    }

    #[test]
    fn round_trips_graph_json_cleanly() {
        let mut g = ModelGraph::new("RoundTripNet", ModelFamily::UNet)
            .with_description("Medical segmentation test");
        assert!(g.add_group(Subgraph::new("enc", "Encoder").with_role("encoder")).is_ok());
        assert!(g.add_node(ModelNode::new("in", "Input", OpKind::Input)).is_ok());
        assert!(g.add_node(
            ModelNode::new("c1", "Conv1", OpKind::Conv2d { kernel: (3, 3), stride: (1, 1), padding: (1, 1) })
                .in_group("enc")
                .with_output(TensorSpec::new("f1", TensorShape::from_static(&[1, 64, 128, 128]), DType::F32))
                .with_params(ParameterStats::trainable(1_792))
        ).is_ok());
        assert!(g.add_node(ModelNode::new("out", "Output", OpKind::Output)).is_ok());
        assert!(g.add_edge(ModelEdge::new("e1", "in", "c1", EdgeKind::DataFlow)).is_ok());
        assert!(g.add_edge(ModelEdge::new("e2", "c1", "out", EdgeKind::DataFlow)).is_ok());

        let json = graph_to_json(&g);
        let parsed = graph_from_json(&json);
        assert!(parsed.is_ok());
        if let Ok(p) = parsed {
            assert_eq!(p.name, "RoundTripNet");
            assert_eq!(p.family, ModelFamily::UNet);
            assert_eq!(p.nodes.len(), 3);
            assert_eq!(p.edges.len(), 2);
            assert_eq!(p.groups.len(), 1);
            assert_eq!(p.summary().total_params, 1_792);
            assert!(validate_graph(&p).is_valid);
        }
    }

    #[test]
    fn rejects_deeply_nested_json_without_stack_overflow() {
        let deep = "[".repeat(128) + &"]".repeat(128);
        let res = graph_from_json(&deep);
        assert!(res.is_err());
    }
}
