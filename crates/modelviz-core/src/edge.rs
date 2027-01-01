//! Model graph edges representing tensor flow, residuals, recurrence, and voting.

use crate::{EdgeId, NodeId, TensorSpec};

/// Semantic kind of connection between two nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EdgeKind {
    /// Primary forward tensor data flow.
    DataFlow,
    /// Residual / identity shortcut skip connection.
    ResidualSkip,
    /// Cross-path concatenation skip (e.g. U-Net encoder → decoder).
    SkipConcat,
    /// Attention weight or key/value routing.
    AttentionMap,
    /// Recurrent hidden/cell state feedback edge (permitted cycle).
    RecurrentState,
    /// Graph message passing edge between nodes/neighborhoods.
    MessagePassing,
    /// Ensemble vote / aggregation branch.
    EnsembleVote,
    /// Conditional control-flow edge.
    ControlFlow,
}

impl EdgeKind {
    /// Canonical label for legends and JSON serialization.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::DataFlow => "data_flow",
            Self::ResidualSkip => "residual_skip",
            Self::SkipConcat => "skip_concat",
            Self::AttentionMap => "attention_map",
            Self::RecurrentState => "recurrent_state",
            Self::MessagePassing => "message_passing",
            Self::EnsembleVote => "ensemble_vote",
            Self::ControlFlow => "control_flow",
        }
    }

    /// Whether this edge is allowed to form a cycle in the graph.
    #[must_use]
    pub const fn allows_cycle(self) -> bool {
        matches!(self, Self::RecurrentState | Self::MessagePassing)
    }
}

/// Directed edge connecting two nodes in a [`crate::ModelGraph`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelEdge {
    /// Unique edge identifier.
    pub id: EdgeId,
    /// Source node identifier.
    pub source: NodeId,
    /// Target node identifier.
    pub target: NodeId,
    /// Semantic edge kind.
    pub kind: EdgeKind,
    /// Optional tensor metadata flowing along this edge.
    pub tensor: Option<TensorSpec>,
    /// Optional short label override for rendering.
    pub label: Option<String>,
}

impl ModelEdge {
    /// Creates a new directed edge.
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        source: impl Into<String>,
        target: impl Into<String>,
        kind: EdgeKind,
    ) -> Self {
        Self {
            id: EdgeId::new(id),
            source: NodeId::new(source),
            target: NodeId::new(target),
            kind,
            tensor: None,
            label: None,
        }
    }

    /// Attaches tensor metadata to this edge.
    #[must_use]
    pub fn with_tensor(mut self, tensor: TensorSpec) -> Self {
        self.tensor = Some(tensor);
        self
    }

    /// Attaches a short label to this edge.
    #[must_use]
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }
}
