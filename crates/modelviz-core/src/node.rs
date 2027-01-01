//! Model graph nodes, operations, parameters, execution and coverage metadata.

use std::collections::BTreeMap;

use crate::{GroupId, NodeId, TensorSpec};

/// High-level semantic category of an operation, used by visual grammars and themes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NodeCategory {
    /// Model input or output boundary.
    Io,
    /// Convolution / transposed convolution.
    Convolution,
    /// Attention / self-attention / cross-attention.
    Attention,
    /// Linear / dense / MLP / projection.
    Linear,
    /// Normalization (BatchNorm, LayerNorm, RMSNorm, GroupNorm).
    Normalization,
    /// Activation (ReLU, GELU, SiLU, Softmax, etc.).
    Activation,
    /// Pooling / downsampling / upsampling.
    Pooling,
    /// Structural merge/split (Add, Concat, Residual, Split).
    Structural,
    /// Embedding / positional encoding / patchify.
    Embedding,
    /// Recurrent / stateful cell (LSTM, GRU, RNN).
    Recurrent,
    /// Graph neural network message passing / aggregation.
    Graph,
    /// Classical ML estimator, tree, kernel, clustering, or scaler.
    Classical,
    /// Regularization (Dropout, DropPath).
    Regularization,
    /// Custom or opaque operation.
    Custom,
}

impl NodeCategory {
    /// Human-readable label for legends and tooltips.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Io => "I/O",
            Self::Convolution => "Convolution",
            Self::Attention => "Attention",
            Self::Linear => "Linear / MLP",
            Self::Normalization => "Normalization",
            Self::Activation => "Activation",
            Self::Pooling => "Pooling / Resize",
            Self::Structural => "Structural / Merge",
            Self::Embedding => "Embedding",
            Self::Recurrent => "Recurrent",
            Self::Graph => "Graph / MPNN",
            Self::Classical => "Classical ML",
            Self::Regularization => "Regularization",
            Self::Custom => "Custom",
        }
    }
}

/// Specific operation kind carried by a [`ModelNode`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpKind {
    /// Input tensor placeholder.
    Input,
    /// Output tensor sink.
    Output,
    /// 2D Convolution (`kernel`, `stride`, `padding`).
    Conv2d {
        /// Kernel height/width.
        kernel: (usize, usize),
        /// Stride height/width.
        stride: (usize, usize),
        /// Padding height/width.
        padding: (usize, usize),
    },
    /// Transposed 2D convolution / up-convolution.
    ConvTranspose2d {
        /// Kernel height/width.
        kernel: (usize, usize),
        /// Stride height/width.
        stride: (usize, usize),
    },
    /// Multi-head self/cross attention.
    MultiHeadAttention {
        /// Number of attention heads.
        heads: usize,
        /// Per-head dimension.
        head_dim: usize,
    },
    /// Fully connected / linear projection.
    Linear {
        /// Input features.
        in_features: usize,
        /// Output features.
        out_features: usize,
    },
    /// Normalization layer (e.g. `BatchNorm2d`, `LayerNorm`, `RMSNorm`).
    Norm {
        /// Normalization variant name.
        variant: String,
    },
    /// Nonlinear activation function (e.g. `ReLU`, `GELU`, `SiLU`).
    Activation {
        /// Activation name.
        name: String,
    },
    /// Spatial pooling (`MaxPool2d`, `AvgPool2d`, `AdaptiveAvgPool2d`).
    Pool {
        /// Pool variant.
        variant: String,
        /// Kernel size if fixed.
        kernel: Option<(usize, usize)>,
    },
    /// Spatial upsampling.
    Upsample {
        /// Scale factor.
        scale: usize,
        /// Mode (`nearest`, `bilinear`).
        mode: String,
    },
    /// Residual / elementwise addition.
    Add,
    /// Channel or feature concatenation.
    Concat {
        /// Concatenation axis.
        dim: isize,
    },
    /// Flatten tensor dimensions.
    Flatten,
    /// Token/patch/positional embedding.
    Embedding {
        /// Embedding description.
        detail: String,
    },
    /// Residual block wrapper or fused op.
    ResidualBlock {
        /// Block variant (e.g. `Bottleneck`, `BasicBlock`).
        variant: String,
    },
    /// GNN message passing layer (GCN, GAT, GraphSAGE, MPNN).
    MessagePassing {
        /// Layer variant.
        variant: String,
        /// Aggregation scheme (`sum`, `mean`, `max`, `attn`).
        aggregation: String,
    },
    /// Recurrent cell (`LSTM`, `GRU`, `RNN`).
    RecurrentCell {
        /// Cell variant.
        variant: String,
    },
    /// Classical decision tree node/estimator.
    DecisionTree {
        /// Maximum depth.
        max_depth: usize,
        /// Number of leaves.
        leaves: usize,
    },
    /// Ensemble aggregation (`soft_vote`, `majority_vote`, `mean`).
    EnsembleAggregator {
        /// Aggregation strategy.
        strategy: String,
    },
    /// Classical preprocessing or transform (`StandardScaler`, `PCA`, `TF-IDF`).
    Transform {
        /// Transform name.
        name: String,
    },
    /// Dropout / stochastic depth.
    Dropout {
        /// Drop probability in basis points (e.g. 1000 = 0.10).
        rate_bps: u16,
    },
    /// Custom user-defined or opaque operation.
    Custom {
        /// Operation name.
        name: String,
    },
}

impl OpKind {
    /// Returns the semantic [`NodeCategory`] for this operation.
    #[must_use]
    pub fn category(&self) -> NodeCategory {
        match self {
            Self::Input | Self::Output => NodeCategory::Io,
            Self::Conv2d { .. } | Self::ConvTranspose2d { .. } | Self::ResidualBlock { .. } => {
                NodeCategory::Convolution
            }
            Self::MultiHeadAttention { .. } => NodeCategory::Attention,
            Self::Linear { .. } => NodeCategory::Linear,
            Self::Norm { .. } => NodeCategory::Normalization,
            Self::Activation { .. } => NodeCategory::Activation,
            Self::Pool { .. } | Self::Upsample { .. } => NodeCategory::Pooling,
            Self::Add | Self::Concat { .. } | Self::Flatten => NodeCategory::Structural,
            Self::Embedding { .. } => NodeCategory::Embedding,
            Self::RecurrentCell { .. } => NodeCategory::Recurrent,
            Self::MessagePassing { .. } => NodeCategory::Graph,
            Self::DecisionTree { .. } | Self::EnsembleAggregator { .. } | Self::Transform { .. } => {
                NodeCategory::Classical
            }
            Self::Dropout { .. } => NodeCategory::Regularization,
            Self::Custom { .. } => NodeCategory::Custom,
        }
    }

    /// Short concise operation signature for diagram rendering.
    #[must_use]
    pub fn signature(&self) -> String {
        match self {
            Self::Input => "Input".to_string(),
            Self::Output => "Output".to_string(),
            Self::Conv2d {
                kernel,
                stride,
                padding,
            } => format!(
                "Conv2d k={}x{} s={} p={}",
                kernel.0, kernel.1, stride.0, padding.0
            ),
            Self::ConvTranspose2d { kernel, stride } => {
                format!("ConvT2d k={}x{} s={}", kernel.0, kernel.1, stride.0)
            }
            Self::MultiHeadAttention { heads, head_dim } => {
                format!("MHA ({heads} heads × {head_dim}d)")
            }
            Self::Linear {
                in_features,
                out_features,
            } => format!("Linear {in_features}→{out_features}"),
            Self::Norm { variant } => variant.clone(),
            Self::Activation { name } => name.clone(),
            Self::Pool { variant, kernel } => match kernel {
                Some((kh, kw)) => format!("{variant} {kh}×{kw}"),
                None => variant.clone(),
            },
            Self::Upsample { scale, mode } => format!("Upsample ×{scale} ({mode})"),
            Self::Add => "Add (⊕)".to_string(),
            Self::Concat { dim } => format!("Concat (dim={dim})"),
            Self::Flatten => "Flatten".to_string(),
            Self::Embedding { detail } => detail.clone(),
            Self::ResidualBlock { variant } => variant.clone(),
            Self::MessagePassing {
                variant,
                aggregation,
            } => format!("{variant} (agg={aggregation})"),
            Self::RecurrentCell { variant } => variant.clone(),
            Self::DecisionTree { max_depth, leaves } => {
                format!("Tree (d={max_depth}, L={leaves})")
            }
            Self::EnsembleAggregator { strategy } => format!("Aggregate ({strategy})"),
            Self::Transform { name } => name.clone(),
            Self::Dropout { rate_bps } => {
                format!("Dropout p={:.2}", f64::from(*rate_bps) / 10_000.0)
            }
            Self::Custom { name } => name.clone(),
        }
    }
}

/// Parameter statistics attached to a node.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParameterStats {
    /// Total parameter count.
    pub total: u64,
    /// Trainable parameter count.
    pub trainable: u64,
    /// Whether parameters are shared with another node.
    pub shared: bool,
}

impl ParameterStats {
    /// Creates parameter stats assuming all parameters are trainable.
    #[must_use]
    pub const fn trainable(total: u64) -> Self {
        Self {
            total,
            trainable: total,
            shared: false,
        }
    }

    /// Creates parameter stats for frozen weights.
    #[must_use]
    pub const fn frozen(total: u64) -> Self {
        Self {
            total,
            trainable: 0,
            shared: false,
        }
    }

    /// Returns frozen parameter count.
    #[must_use]
    pub const fn frozen_count(&self) -> u64 {
        self.total.saturating_sub(self.trainable)
    }
}

/// Execution and compute cost metadata for a node.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ExecutionStats {
    /// Estimated multiply-add FLOPs.
    pub flops: Option<u64>,
    /// Measured or estimated activation memory in bytes.
    pub activation_bytes: Option<u64>,
    /// Measured latency in microseconds.
    pub latency_us: Option<f64>,
}

/// Research-grade coverage status distinguishing verified vs inferred structure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CoverageStatus {
    /// Extracted deterministically and verified.
    Verified,
    /// Inferred statically from module/type metadata.
    Inferred,
    /// Contains unresolved dynamic or custom ops.
    Unresolved,
    /// Unsupported component rendered as an opaque placeholder.
    Unsupported,
    /// Execution depends on runtime input values/branches.
    RuntimeDependent,
}

impl CoverageStatus {
    /// Short canonical identifier.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Verified => "verified",
            Self::Inferred => "inferred",
            Self::Unresolved => "unresolved",
            Self::Unsupported => "unsupported",
            Self::RuntimeDependent => "runtime_dependent",
        }
    }
}

/// A single node in the universal [`crate::ModelGraph`] IR.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelNode {
    /// Unique identifier.
    pub id: NodeId,
    /// Display name.
    pub name: String,
    /// Semantic operation kind.
    pub op: OpKind,
    /// Optional hierarchical group/subgraph membership.
    pub group: Option<GroupId>,
    /// Input tensor specifications.
    pub inputs: Vec<TensorSpec>,
    /// Output tensor specifications.
    pub outputs: Vec<TensorSpec>,
    /// Parameter counts and trainability.
    pub params: ParameterStats,
    /// Compute cost statistics.
    pub execution: ExecutionStats,
    /// Provenance/confidence status for this node.
    pub coverage: CoverageStatus,
    /// Optional source location (`file:line`).
    pub source_location: Option<String>,
    /// Arbitrary deterministic key-value metadata.
    pub metadata: BTreeMap<String, String>,
}

impl ModelNode {
    /// Constructs a new [`ModelNode`] with verified coverage and default stats.
    #[must_use]
    pub fn new(id: impl Into<String>, name: impl Into<String>, op: OpKind) -> Self {
        Self {
            id: NodeId::new(id),
            name: name.into(),
            op,
            group: None,
            inputs: Vec::new(),
            outputs: Vec::new(),
            params: ParameterStats::default(),
            execution: ExecutionStats::default(),
            coverage: CoverageStatus::Verified,
            source_location: None,
            metadata: BTreeMap::new(),
        }
    }

    /// Assigns this node to a hierarchical group.
    #[must_use]
    pub fn in_group(mut self, group: impl Into<String>) -> Self {
        self.group = Some(GroupId::new(group));
        self
    }

    /// Adds an input tensor spec.
    #[must_use]
    pub fn with_input(mut self, spec: TensorSpec) -> Self {
        self.inputs.push(spec);
        self
    }

    /// Adds an output tensor spec.
    #[must_use]
    pub fn with_output(mut self, spec: TensorSpec) -> Self {
        self.outputs.push(spec);
        self
    }

    /// Sets parameter statistics.
    #[must_use]
    pub fn with_params(mut self, params: ParameterStats) -> Self {
        self.params = params;
        self
    }

    /// Sets execution statistics.
    #[must_use]
    pub fn with_execution(mut self, execution: ExecutionStats) -> Self {
        self.execution = execution;
        self
    }

    /// Sets coverage status.
    #[must_use]
    pub fn with_coverage(mut self, coverage: CoverageStatus) -> Self {
        self.coverage = coverage;
        self
    }

    /// Inserts a metadata entry.
    #[must_use]
    pub fn with_meta(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.metadata.insert(key.into(), value.into());
        self
    }

    /// Returns the node's semantic category.
    #[must_use]
    pub fn category(&self) -> NodeCategory {
        self.op.category()
    }
}
