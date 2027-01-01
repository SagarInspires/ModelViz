//! Visual grammar types and positioned scene representation.

use modelviz_core::{EdgeKind, GroupId, ModelFamily, NodeId};

/// Visual glyph grammar chosen for a node based on model family and operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NodeGlyph {
    /// Rounded pill for input/output boundaries.
    IoPill,
    /// Stacked 3D-hint feature-map block (CNNs / convolutions).
    FeatureMapBlock,
    /// Attention / Transformer block with head indicator bars.
    AttentionBlock,
    /// Circular/octagonal merge symbol (`⊕`, `‖`).
    MergeSymbol,
    /// Branching mini-tree icon inside card (decision trees).
    TreeCard,
    /// Node-and-edge cluster glyph (GNN message passing).
    GraphCluster,
    /// Clean architectural card for general ops.
    StandardCard,
}

/// Positioned node in canvas coordinates (origin top-left, pixels).
#[derive(Debug, Clone, PartialEq)]
pub struct PositionedNode {
    /// Node identifier matching [`modelviz_core::ModelGraph`].
    pub id: NodeId,
    /// Left X coordinate.
    pub x: f64,
    /// Top Y coordinate.
    pub y: f64,
    /// Box width.
    pub width: f64,
    /// Box height.
    pub height: f64,
    /// Logical layer index.
    pub layer: usize,
    /// Relative visual depth (0.0..=1.0) used by modern 3D-inspired theme.
    pub depth_ratio: f64,
    /// Visual glyph grammar.
    pub glyph: NodeGlyph,
}

impl PositionedNode {
    /// Center X coordinate.
    #[must_use]
    pub fn cx(&self) -> f64 {
        self.x + self.width * 0.5
    }

    /// Center Y coordinate.
    #[must_use]
    pub fn cy(&self) -> f64 {
        self.y + self.height * 0.5
    }

    /// Right X coordinate.
    #[must_use]
    pub fn right(&self) -> f64 {
        self.x + self.width
    }

    /// Bottom Y coordinate.
    #[must_use]
    pub fn bottom(&self) -> f64 {
        self.y + self.height
    }
}

/// Positioned bounding box around a hierarchical subgraph group.
#[derive(Debug, Clone, PartialEq)]
pub struct PositionedGroup {
    /// Group identifier.
    pub id: GroupId,
    /// Display label.
    pub label: String,
    /// Optional semantic role (`encoder`, `decoder`, `bottleneck`, etc.).
    pub role: Option<String>,
    /// Left X coordinate.
    pub x: f64,
    /// Top Y coordinate.
    pub y: f64,
    /// Box width.
    pub width: f64,
    /// Box height.
    pub height: f64,
}

/// Cubic Bézier curve routed between two nodes.
#[derive(Debug, Clone, PartialEq)]
pub struct RoutedEdge {
    /// Source node ID.
    pub source: NodeId,
    /// Target node ID.
    pub target: NodeId,
    /// Semantic edge kind.
    pub kind: EdgeKind,
    /// Start point `(x0, y0)`.
    pub start: (f64, f64),
    /// First control point `(cx1, cy1)`.
    pub ctrl1: (f64, f64),
    /// Second control point `(cx2, cy2)`.
    pub ctrl2: (f64, f64),
    /// End point `(x3, y3)`.
    pub end: (f64, f64),
    /// Optional edge label position and text.
    pub label: Option<((f64, f64), String)>,
}

/// Complete deterministic scene geometry computed for a [`modelviz_core::ModelGraph`].
#[derive(Debug, Clone, PartialEq)]
pub struct SceneLayout {
    /// Canvas width (excluding outer chrome margins).
    pub width: f64,
    /// Canvas height (excluding outer chrome margins).
    pub height: f64,
    /// Architecture family layout policy used.
    pub family: ModelFamily,
    /// Positioned nodes.
    pub nodes: Vec<PositionedNode>,
    /// Positioned hierarchical group containers.
    pub groups: Vec<PositionedGroup>,
    /// Routed edges.
    pub edges: Vec<RoutedEdge>,
}

impl SceneLayout {
    /// Looks up a positioned node by ID.
    #[must_use]
    pub fn node(&self, id: &NodeId) -> Option<&PositionedNode> {
        self.nodes.iter().find(|n| &n.id == id)
    }
}
