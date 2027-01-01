//! Universal framework-independent Model Intermediate Representation (IR).

use std::collections::{BTreeMap, BTreeSet};

use crate::{CoverageStatus, GroupId, ModelEdge, ModelNode, ModelVizError, NodeId};

/// Architecture family used for visual grammar selection and layout policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelFamily {
    /// Convolutional / residual vision network (CNN, ResNet, VGG, EfficientNet).
    Cnn,
    /// Transformer / attention-based architecture (BERT, GPT, ViT).
    Transformer,
    /// Symmetric encoder-decoder with skip concatenations (U-Net, V-Net).
    UNet,
    /// Graph neural network (GCN, GAT, MPNN, GraphSAGE).
    Gnn,
    /// Recurrent network (RNN, LSTM, GRU).
    Rnn,
    /// Classical ML model, tree ensemble, or preprocessing pipeline.
    ClassicalEnsemble,
    /// Generic directed / cyclic computation graph.
    Generic,
}

impl ModelFamily {
    /// Canonical string identifier.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Cnn => "cnn",
            Self::Transformer => "transformer",
            Self::UNet => "unet",
            Self::Gnn => "gnn",
            Self::Rnn => "rnn",
            Self::ClassicalEnsemble => "classical_ensemble",
            Self::Generic => "generic",
        }
    }

    /// Human-readable title for legends and report headers.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Cnn => "CNN / Residual Network",
            Self::Transformer => "Transformer Architecture",
            Self::UNet => "U-Net Encoder-Decoder",
            Self::Gnn => "Graph Neural Network",
            Self::Rnn => "Recurrent Neural Network",
            Self::ClassicalEnsemble => "Classical ML Ensemble / Pipeline",
            Self::Generic => "General Model Graph",
        }
    }
}

/// Hierarchical group / subgraph container (e.g., Stage 1, Encoder Block, Transformer Layer).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Subgraph {
    /// Unique group identifier.
    pub id: GroupId,
    /// Human-readable label.
    pub label: String,
    /// Optional parent group for nested hierarchy.
    pub parent: Option<GroupId>,
    /// Optional visual role hint (e.g., `"encoder"`, `"decoder"`, `"bottleneck"`, `"block"`).
    pub role: Option<String>,
}

impl Subgraph {
    /// Creates a new subgraph container.
    #[must_use]
    pub fn new(id: impl Into<String>, label: impl Into<String>) -> Self {
        Self {
            id: GroupId::new(id),
            label: label.into(),
            parent: None,
            role: None,
        }
    }

    /// Assigns a semantic role hint.
    #[must_use]
    pub fn with_role(mut self, role: impl Into<String>) -> Self {
        self.role = Some(role.into());
        self
    }

    /// Assigns a parent subgraph.
    #[must_use]
    pub fn with_parent(mut self, parent: impl Into<String>) -> Self {
        self.parent = Some(GroupId::new(parent));
        self
    }
}

/// Reproducibility provenance recorded alongside every model graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Provenance {
    /// Source framework (`pytorch`, `onnx`, `sklearn`, `modelviz-builtin`, etc.).
    pub framework: String,
    /// Framework version string.
    pub framework_version: String,
    /// Extraction mode (`static_fx`, `torch_export`, `runtime_trace`, `introspection`).
    pub extraction_mode: String,
    /// Tool version producing this IR.
    pub tool_version: String,
}

impl Default for Provenance {
    fn default() -> Self {
        Self {
            framework: "modelviz-ir".to_string(),
            framework_version: "0.1.0".to_string(),
            extraction_mode: "static_ir".to_string(),
            tool_version: env!("CARGO_PKG_VERSION").to_string(),
        }
    }
}

/// Aggregate summary statistics computed from a [`ModelGraph`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphSummary {
    /// Number of nodes.
    pub node_count: usize,
    /// Number of edges.
    pub edge_count: usize,
    /// Number of hierarchical groups.
    pub group_count: usize,
    /// Total parameter count across nodes (excluding shared duplicates if flagged).
    pub total_params: u64,
    /// Total trainable parameters.
    pub trainable_params: u64,
    /// Total estimated FLOPs when available.
    pub total_flops: u64,
    /// Number of nodes with [`CoverageStatus::Verified`].
    pub verified_nodes: usize,
    /// Number of nodes with non-verified coverage.
    pub non_verified_nodes: usize,
}

/// Complete framework-independent intermediate representation of an ML/DL model.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelGraph {
    /// Model name.
    pub name: String,
    /// Short model description / subtitle.
    pub description: String,
    /// Detected or declared architecture family.
    pub family: ModelFamily,
    /// All nodes in deterministic insertion order.
    pub nodes: Vec<ModelNode>,
    /// All edges in deterministic insertion order.
    pub edges: Vec<ModelEdge>,
    /// Hierarchical subgraphs/blocks.
    pub groups: Vec<Subgraph>,
    /// Entry-point node IDs.
    pub inputs: Vec<NodeId>,
    /// Output sink node IDs.
    pub outputs: Vec<NodeId>,
    /// Reproducibility provenance metadata.
    pub provenance: Provenance,
    /// Arbitrary deterministic model metadata.
    pub metadata: BTreeMap<String, String>,
}

impl ModelGraph {
    /// Creates an empty [`ModelGraph`].
    #[must_use]
    pub fn new(name: impl Into<String>, family: ModelFamily) -> Self {
        Self {
            name: name.into(),
            description: String::new(),
            family,
            nodes: Vec::new(),
            edges: Vec::new(),
            groups: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            provenance: Provenance::default(),
            metadata: BTreeMap::new(),
        }
    }

    /// Sets the model description.
    #[must_use]
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = description.into();
        self
    }

    /// Sets provenance metadata.
    #[must_use]
    pub fn with_provenance(mut self, provenance: Provenance) -> Self {
        self.provenance = provenance;
        self
    }

    /// Inserts a node, rejecting duplicate node IDs.
    pub fn add_node(&mut self, node: ModelNode) -> Result<(), ModelVizError> {
        if self.nodes.iter().any(|n| n.id == node.id) {
            return Err(ModelVizError::DuplicateId {
                kind: "node",
                id: node.id.0,
            });
        }
        self.nodes.push(node);
        Ok(())
    }

    /// Inserts an edge, rejecting duplicate edge IDs or missing endpoint nodes.
    pub fn add_edge(&mut self, edge: ModelEdge) -> Result<(), ModelVizError> {
        if self.edges.iter().any(|e| e.id == edge.id) {
            return Err(ModelVizError::DuplicateId {
                kind: "edge",
                id: edge.id.0,
            });
        }
        if !self.nodes.iter().any(|n| n.id == edge.source) {
            return Err(ModelVizError::MissingNode(edge.source.0));
        }
        if !self.nodes.iter().any(|n| n.id == edge.target) {
            return Err(ModelVizError::MissingNode(edge.target.0));
        }
        self.edges.push(edge);
        Ok(())
    }

    /// Inserts a subgraph group, rejecting duplicate group IDs.
    pub fn add_group(&mut self, group: Subgraph) -> Result<(), ModelVizError> {
        if self.groups.iter().any(|g| g.id == group.id) {
            return Err(ModelVizError::DuplicateId {
                kind: "group",
                id: group.id.0,
            });
        }
        self.groups.push(group);
        Ok(())
    }

    /// Looks up a node by ID.
    #[must_use]
    pub fn node(&self, id: &NodeId) -> Option<&ModelNode> {
        self.nodes.iter().find(|n| &n.id == id)
    }

    /// Computes aggregate summary statistics for this graph.
    #[must_use]
    pub fn summary(&self) -> GraphSummary {
        let mut total_params = 0u64;
        let mut trainable_params = 0u64;
        let mut total_flops = 0u64;
        let mut verified_nodes = 0usize;
        let mut non_verified_nodes = 0usize;

        for node in &self.nodes {
            if !node.params.shared {
                total_params = total_params.saturating_add(node.params.total);
                trainable_params = trainable_params.saturating_add(node.params.trainable);
            }
            if let Some(flops) = node.execution.flops {
                total_flops = total_flops.saturating_add(flops);
            }
            if node.coverage == CoverageStatus::Verified {
                verified_nodes += 1;
            } else {
                non_verified_nodes += 1;
            }
        }

        GraphSummary {
            node_count: self.nodes.len(),
            edge_count: self.edges.len(),
            group_count: self.groups.len(),
            total_params,
            trainable_params,
            total_flops,
            verified_nodes,
            non_verified_nodes,
        }
    }

    /// Returns unique semantic categories present in the graph, sorted deterministically.
    #[must_use]
    pub fn categories(&self) -> Vec<crate::NodeCategory> {
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        for node in &self.nodes {
            let cat = node.category();
            let key = cat.label();
            if seen.insert(key) {
                out.push(cat);
            }
        }
        out
    }

    /// Formats a large integer count concisely (`1.24M`, `25.6K`, `42`).
    #[must_use]
    pub fn format_count(n: u64) -> String {
        if n >= 1_000_000_000 {
            format!("{:.2}B", n as f64 / 1_000_000_000.0)
        } else if n >= 1_000_000 {
            format!("{:.2}M", n as f64 / 1_000_000.0)
        } else if n >= 1_000 {
            format!("{:.1}K", n as f64 / 1_000.0)
        } else {
            n.to_string()
        }
    }
}
