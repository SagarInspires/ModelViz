//! Built-in reference models demonstrating all five visual grammars.

use modelviz_core::{
    DType, EdgeKind, ExecutionStats, ModelEdge, ModelFamily, ModelGraph, ModelNode, ModelVizError,
    NodeId, OpKind, ParameterStats, Provenance, Subgraph, TensorShape, TensorSpec,
};

fn tensor(name: &str, dims: &[usize]) -> TensorSpec {
    TensorSpec::new(name, TensorShape::from_static(dims), DType::F32)
}

/// Builds a ResNet-18 style CNN graph with residual skip connections.
pub fn build_resnet18() -> Result<ModelGraph, ModelVizError> {
    let mut g = ModelGraph::new("ResNet-18", ModelFamily::Cnn)
        .with_description("ImageNet classification backbone with residual skip connections")
        .with_provenance(Provenance {
            framework: "modelviz-zoo".to_string(),
            framework_version: "0.1.0".to_string(),
            extraction_mode: "verified_spec".to_string(),
            tool_version: env!("CARGO_PKG_VERSION").to_string(),
        });

    g.add_group(Subgraph::new("stem", "Stem").with_role("stem"))?;
    g.add_group(Subgraph::new("stage1", "Stage 1 · 64ch").with_role("block"))?;
    g.add_group(Subgraph::new("stage2", "Stage 2 · 128ch").with_role("block"))?;
    g.add_group(Subgraph::new("head", "Classifier Head").with_role("head"))?;

    g.add_node(ModelNode::new("input", "Input Image", OpKind::Input).with_output(tensor("x", &[1, 3, 224, 224])))?;
    g.add_node(
        ModelNode::new("conv1", "Conv1 + BN + ReLU", OpKind::Conv2d { kernel: (7, 7), stride: (2, 2), padding: (3, 3) })
            .in_group("stem")
            .with_output(tensor("c1", &[1, 64, 112, 112]))
            .with_params(ParameterStats::trainable(9_536))
            .with_execution(ExecutionStats { flops: Some(118_000_000), ..ExecutionStats::default() }),
    )?;
    g.add_node(
        ModelNode::new("pool1", "MaxPool", OpKind::Pool { variant: "MaxPool2d".to_string(), kernel: Some((3, 3)) })
            .in_group("stem")
            .with_output(tensor("p1", &[1, 64, 56, 56])),
    )?;

    g.add_node(
        ModelNode::new("s1_b1", "BasicBlock 1", OpKind::ResidualBlock { variant: "Conv3×3 ×2".to_string() })
            .in_group("stage1")
            .with_output(tensor("s1", &[1, 64, 56, 56]))
            .with_params(ParameterStats::trainable(147_968))
            .with_execution(ExecutionStats { flops: Some(462_000_000), ..ExecutionStats::default() }),
    )?;
    g.add_node(
        ModelNode::new("s1_add", "Add", OpKind::Add)
            .in_group("stage1")
            .with_output(tensor("s1_out", &[1, 64, 56, 56])),
    )?;

    g.add_node(
        ModelNode::new("s2_b1", "BasicBlock 2", OpKind::ResidualBlock { variant: "Conv3×3 (s=2)".to_string() })
            .in_group("stage2")
            .with_output(tensor("s2", &[1, 128, 28, 28]))
            .with_params(ParameterStats::trainable(525_568))
            .with_execution(ExecutionStats { flops: Some(412_000_000), ..ExecutionStats::default() }),
    )?;
    g.add_node(
        ModelNode::new("s2_add", "Add", OpKind::Add)
            .in_group("stage2")
            .with_output(tensor("s2_out", &[1, 128, 28, 28])),
    )?;

    g.add_node(
        ModelNode::new("gap", "Global AvgPool", OpKind::Pool { variant: "AdaptiveAvgPool".to_string(), kernel: None })
            .in_group("head")
            .with_output(tensor("g", &[1, 512, 1, 1])),
    )?;
    g.add_node(
        ModelNode::new("fc", "Classifier", OpKind::Linear { in_features: 512, out_features: 1000 })
            .in_group("head")
            .with_output(tensor("logits", &[1, 1000]))
            .with_params(ParameterStats::trainable(513_000))
            .with_execution(ExecutionStats { flops: Some(512_000), ..ExecutionStats::default() }),
    )?;
    g.add_node(ModelNode::new("output", "Logits", OpKind::Output).with_input(tensor("logits", &[1, 1000])))?;

    g.add_edge(ModelEdge::new("e1", "input", "conv1", EdgeKind::DataFlow).with_tensor(tensor("x", &[1, 3, 224, 224])))?;
    g.add_edge(ModelEdge::new("e2", "conv1", "pool1", EdgeKind::DataFlow))?;
    g.add_edge(ModelEdge::new("e3", "pool1", "s1_b1", EdgeKind::DataFlow))?;
    g.add_edge(ModelEdge::new("e4", "s1_b1", "s1_add", EdgeKind::DataFlow))?;
    g.add_edge(ModelEdge::new("e5", "pool1", "s1_add", EdgeKind::ResidualSkip).with_label("identity"))?;
    g.add_edge(ModelEdge::new("e6", "s1_add", "s2_b1", EdgeKind::DataFlow))?;
    g.add_edge(ModelEdge::new("e7", "s2_b1", "s2_add", EdgeKind::DataFlow))?;
    g.add_edge(ModelEdge::new("e8", "s1_add", "s2_add", EdgeKind::ResidualSkip).with_label("1×1 proj"))?;
    g.add_edge(ModelEdge::new("e9", "s2_add", "gap", EdgeKind::DataFlow))?;
    g.add_edge(ModelEdge::new("e10", "gap", "fc", EdgeKind::DataFlow))?;
    g.add_edge(ModelEdge::new("e11", "fc", "output", EdgeKind::DataFlow))?;

    g.inputs.push(NodeId::new("input"));
    g.outputs.push(NodeId::new("output"));
    Ok(g)
}

/// Builds a Transformer encoder block graph with attention heads & residual paths.
pub fn build_transformer() -> Result<ModelGraph, ModelVizError> {
    let mut g = ModelGraph::new("ViT-Base Encoder", ModelFamily::Transformer)
        .with_description("Multi-head self-attention block with pre-LayerNorm and residual MLP")
        .with_provenance(Provenance {
            framework: "modelviz-zoo".to_string(),
            framework_version: "0.1.0".to_string(),
            extraction_mode: "verified_spec".to_string(),
            tool_version: env!("CARGO_PKG_VERSION").to_string(),
        });

    g.add_group(Subgraph::new("attn_grp", "Self-Attention Sublayer").with_role("block"))?;
    g.add_group(Subgraph::new("mlp_grp", "Feed-Forward Sublayer").with_role("block"))?;

    g.add_node(ModelNode::new("input", "Tokens + Pos", OpKind::Input).with_output(tensor("tok", &[1, 197, 768])))?;
    g.add_node(
        ModelNode::new("emb", "Patch Embed", OpKind::Embedding { detail: "16×16 Conv → 768d".to_string() })
            .with_output(tensor("emb", &[1, 197, 768]))
            .with_params(ParameterStats::trainable(590_592)),
    )?;
    g.add_node(
        ModelNode::new("ln1", "LayerNorm 1", OpKind::Norm { variant: "LayerNorm(768)".to_string() })
            .in_group("attn_grp")
            .with_params(ParameterStats::trainable(1_536)),
    )?;
    g.add_node(
        ModelNode::new("mha", "Multi-Head Attn", OpKind::MultiHeadAttention { heads: 12, head_dim: 64 })
            .in_group("attn_grp")
            .with_output(tensor("attn", &[1, 197, 768]))
            .with_params(ParameterStats::trainable(2_362_368))
            .with_execution(ExecutionStats { flops: Some(920_000_000), ..ExecutionStats::default() }),
    )?;
    g.add_node(ModelNode::new("add1", "Add", OpKind::Add).in_group("attn_grp"))?;
    g.add_node(
        ModelNode::new("ln2", "LayerNorm 2", OpKind::Norm { variant: "LayerNorm(768)".to_string() })
            .in_group("mlp_grp")
            .with_params(ParameterStats::trainable(1_536)),
    )?;
    g.add_node(
        ModelNode::new("fc1", "MLP Expand", OpKind::Linear { in_features: 768, out_features: 3072 })
            .in_group("mlp_grp")
            .with_output(tensor("h", &[1, 197, 3072]))
            .with_params(ParameterStats::trainable(2_362_368))
            .with_execution(ExecutionStats { flops: Some(930_000_000), ..ExecutionStats::default() }),
    )?;
    g.add_node(ModelNode::new("gelu", "GELU", OpKind::Activation { name: "GELU".to_string() }).in_group("mlp_grp"))?;
    g.add_node(
        ModelNode::new("fc2", "MLP Project", OpKind::Linear { in_features: 3072, out_features: 768 })
            .in_group("mlp_grp")
            .with_output(tensor("out_h", &[1, 197, 768]))
            .with_params(ParameterStats::trainable(2_360_064))
            .with_execution(ExecutionStats { flops: Some(929_000_000), ..ExecutionStats::default() }),
    )?;
    g.add_node(ModelNode::new("add2", "Add", OpKind::Add).in_group("mlp_grp"))?;
    g.add_node(ModelNode::new("output", "Hidden States", OpKind::Output).with_input(tensor("z", &[1, 197, 768])))?;

    g.add_edge(ModelEdge::new("e1", "input", "emb", EdgeKind::DataFlow))?;
    g.add_edge(ModelEdge::new("e2", "emb", "ln1", EdgeKind::DataFlow))?;
    g.add_edge(ModelEdge::new("e3", "ln1", "mha", EdgeKind::DataFlow))?;
    g.add_edge(ModelEdge::new("e4", "mha", "add1", EdgeKind::DataFlow))?;
    g.add_edge(ModelEdge::new("e5", "emb", "add1", EdgeKind::ResidualSkip).with_label("residual"))?;
    g.add_edge(ModelEdge::new("e6", "add1", "ln2", EdgeKind::DataFlow))?;
    g.add_edge(ModelEdge::new("e7", "ln2", "fc1", EdgeKind::DataFlow))?;
    g.add_edge(ModelEdge::new("e8", "fc1", "gelu", EdgeKind::DataFlow))?;
    g.add_edge(ModelEdge::new("e9", "gelu", "fc2", EdgeKind::DataFlow))?;
    g.add_edge(ModelEdge::new("e10", "fc2", "add2", EdgeKind::DataFlow))?;
    g.add_edge(ModelEdge::new("e11", "add1", "add2", EdgeKind::ResidualSkip).with_label("residual"))?;
    g.add_edge(ModelEdge::new("e12", "add2", "output", EdgeKind::DataFlow))?;

    g.inputs.push(NodeId::new("input"));
    g.outputs.push(NodeId::new("output"));
    Ok(g)
}

/// Builds a symmetric U-Net encoder-decoder with horizontal skip concatenations.
pub fn build_unet() -> Result<ModelGraph, ModelVizError> {
    let mut g = ModelGraph::new("U-Net Segmentation", ModelFamily::UNet)
        .with_description("Symmetric encoder-decoder with multi-scale skip concatenations")
        .with_provenance(Provenance {
            framework: "modelviz-zoo".to_string(),
            framework_version: "0.1.0".to_string(),
            extraction_mode: "verified_spec".to_string(),
            tool_version: env!("CARGO_PKG_VERSION").to_string(),
        });

    g.add_group(Subgraph::new("enc", "Contracting Path (Encoder)").with_role("encoder"))?;
    g.add_group(Subgraph::new("bot", "Bottleneck").with_role("bottleneck"))?;
    g.add_group(Subgraph::new("dec", "Expansive Path (Decoder)").with_role("decoder"))?;

    g.add_node(ModelNode::new("input", "Input Mask", OpKind::Input).with_output(tensor("x", &[1, 3, 256, 256])))?;
    g.add_node(
        ModelNode::new("e1", "Enc Block 1", OpKind::Conv2d { kernel: (3, 3), stride: (1, 1), padding: (1, 1) })
            .in_group("enc")
            .with_output(tensor("e1", &[1, 64, 256, 256]))
            .with_params(ParameterStats::trainable(38_720)),
    )?;
    g.add_node(
        ModelNode::new("e2", "Enc Block 2", OpKind::Conv2d { kernel: (3, 3), stride: (1, 1), padding: (1, 1) })
            .in_group("enc")
            .with_output(tensor("e2", &[1, 128, 128, 128]))
            .with_params(ParameterStats::trainable(221_440)),
    )?;
    g.add_node(
        ModelNode::new("e3", "Enc Block 3", OpKind::Conv2d { kernel: (3, 3), stride: (1, 1), padding: (1, 1) })
            .in_group("enc")
            .with_output(tensor("e3", &[1, 256, 64, 64]))
            .with_params(ParameterStats::trainable(885_248)),
    )?;
    g.add_node(
        ModelNode::new("b1", "Bottleneck", OpKind::Conv2d { kernel: (3, 3), stride: (1, 1), padding: (1, 1) })
            .in_group("bot")
            .with_output(tensor("b", &[1, 512, 32, 32]))
            .with_params(ParameterStats::trainable(3_539_968))
            .with_execution(ExecutionStats { flops: Some(3_620_000_000), ..ExecutionStats::default() }),
    )?;
    g.add_node(
        ModelNode::new("d3", "Dec Block 3", OpKind::ConvTranspose2d { kernel: (2, 2), stride: (2, 2) })
            .in_group("dec")
            .with_output(tensor("d3", &[1, 256, 64, 64]))
            .with_params(ParameterStats::trainable(1_770_496)),
    )?;
    g.add_node(
        ModelNode::new("d2", "Dec Block 2", OpKind::ConvTranspose2d { kernel: (2, 2), stride: (2, 2) })
            .in_group("dec")
            .with_output(tensor("d2", &[1, 128, 128, 128]))
            .with_params(ParameterStats::trainable(442_880)),
    )?;
    g.add_node(
        ModelNode::new("d1", "Dec Block 1", OpKind::ConvTranspose2d { kernel: (2, 2), stride: (2, 2) })
            .in_group("dec")
            .with_output(tensor("d1", &[1, 64, 256, 256]))
            .with_params(ParameterStats::trainable(110_848)),
    )?;
    g.add_node(ModelNode::new("output", "Seg Map", OpKind::Output).with_input(tensor("m", &[1, 2, 256, 256])))?;

    g.add_edge(ModelEdge::new("u1", "input", "e1", EdgeKind::DataFlow))?;
    g.add_edge(ModelEdge::new("u2", "e1", "e2", EdgeKind::DataFlow).with_label("pool ↓"))?;
    g.add_edge(ModelEdge::new("u3", "e2", "e3", EdgeKind::DataFlow).with_label("pool ↓"))?;
    g.add_edge(ModelEdge::new("u4", "e3", "b1", EdgeKind::DataFlow))?;
    g.add_edge(ModelEdge::new("u5", "b1", "d3", EdgeKind::DataFlow))?;
    g.add_edge(ModelEdge::new("u6", "d3", "d2", EdgeKind::DataFlow).with_label("up ↑"))?;
    g.add_edge(ModelEdge::new("u7", "d2", "d1", EdgeKind::DataFlow).with_label("up ↑"))?;
    g.add_edge(ModelEdge::new("u8", "d1", "output", EdgeKind::DataFlow))?;

    g.add_edge(ModelEdge::new("s1", "e1", "d1", EdgeKind::SkipConcat).with_label("skip concat (64ch)"))?;
    g.add_edge(ModelEdge::new("s2", "e2", "d2", EdgeKind::SkipConcat).with_label("skip concat (128ch)"))?;
    g.add_edge(ModelEdge::new("s3", "e3", "d3", EdgeKind::SkipConcat).with_label("skip concat (256ch)"))?;

    g.inputs.push(NodeId::new("input"));
    g.outputs.push(NodeId::new("output"));
    Ok(g)
}

/// Builds a Graph Neural Network (MPNN / GAT) graph.
pub fn build_gnn() -> Result<ModelGraph, ModelVizError> {
    let mut g = ModelGraph::new("GAT-MPNN", ModelFamily::Gnn)
        .with_description("Message passing graph neural network with attention aggregation")
        .with_provenance(Provenance {
            framework: "modelviz-zoo".to_string(),
            framework_version: "0.1.0".to_string(),
            extraction_mode: "verified_spec".to_string(),
            tool_version: env!("CARGO_PKG_VERSION").to_string(),
        });

    g.add_group(Subgraph::new("mp", "Message Passing Layers").with_role("block"))?;

    g.add_node(ModelNode::new("in", "Graph (X, E)", OpKind::Input).with_output(tensor("node_feat", &[1, 64])))?;
    g.add_node(
        ModelNode::new("proj", "Node Embed", OpKind::Linear { in_features: 64, out_features: 128 })
            .with_params(ParameterStats::trainable(8_320)),
    )?;
    g.add_node(
        ModelNode::new("mp1", "MPNN Layer 1", OpKind::MessagePassing { variant: "GATConv".to_string(), aggregation: "attn".to_string() })
            .in_group("mp")
            .with_params(ParameterStats::trainable(33_280)),
    )?;
    g.add_node(
        ModelNode::new("mp2", "MPNN Layer 2", OpKind::MessagePassing { variant: "GATConv".to_string(), aggregation: "sum".to_string() })
            .in_group("mp")
            .with_params(ParameterStats::trainable(33_280)),
    )?;
    g.add_node(
        ModelNode::new("pool", "Global Pool", OpKind::Pool { variant: "MeanPool".to_string(), kernel: None })
            .with_output(tensor("g_emb", &[1, 128])),
    )?;
    g.add_node(
        ModelNode::new("head", "Readout", OpKind::Linear { in_features: 128, out_features: 10 })
            .with_params(ParameterStats::trainable(1_290)),
    )?;
    g.add_node(ModelNode::new("out", "Graph Label", OpKind::Output))?;

    g.add_edge(ModelEdge::new("g1", "in", "proj", EdgeKind::DataFlow))?;
    g.add_edge(ModelEdge::new("g2", "proj", "mp1", EdgeKind::MessagePassing))?;
    g.add_edge(ModelEdge::new("g3", "mp1", "mp2", EdgeKind::MessagePassing).with_label("messages"))?;
    g.add_edge(ModelEdge::new("g4", "mp2", "pool", EdgeKind::DataFlow))?;
    g.add_edge(ModelEdge::new("g5", "pool", "head", EdgeKind::DataFlow))?;
    g.add_edge(ModelEdge::new("g6", "head", "out", EdgeKind::DataFlow))?;

    g.inputs.push(NodeId::new("in"));
    g.outputs.push(NodeId::new("out"));
    Ok(g)
}

/// Builds a classical ML Random Forest pipeline graph.
pub fn build_random_forest() -> Result<ModelGraph, ModelVizError> {
    let mut g = ModelGraph::new("RandomForest Pipeline", ModelFamily::ClassicalEnsemble)
        .with_description("Preprocessing scaler feeding parallel decision trees with soft voting")
        .with_provenance(Provenance {
            framework: "modelviz-zoo".to_string(),
            framework_version: "0.1.0".to_string(),
            extraction_mode: "introspection".to_string(),
            tool_version: env!("CARGO_PKG_VERSION").to_string(),
        });

    g.add_group(Subgraph::new("forest", "Decision Tree Ensemble").with_role("ensemble"))?;

    g.add_node(ModelNode::new("in", "Tabular Features", OpKind::Input).with_output(tensor("X", &[1, 32])))?;
    g.add_node(ModelNode::new("scaler", "StandardScaler", OpKind::Transform { name: "z-score norm".to_string() }))?;
    for i in 1..=4 {
        let id = format!("t{i}");
        let name = format!("Tree #{i}");
        g.add_node(
            ModelNode::new(id, name, OpKind::DecisionTree { max_depth: 6 + i, leaves: 24 + i * 7 })
                .in_group("forest"),
        )?;
    }
    g.add_node(ModelNode::new("agg", "Soft Voting", OpKind::EnsembleAggregator { strategy: "mean proba".to_string() }))?;
    g.add_node(ModelNode::new("out", "Class Probs", OpKind::Output).with_input(tensor("p", &[1, 3])))?;

    g.add_edge(ModelEdge::new("r0", "in", "scaler", EdgeKind::DataFlow))?;
    for i in 1..=4 {
        g.add_edge(ModelEdge::new(format!("rf_in_{i}"), "scaler", format!("t{i}"), EdgeKind::DataFlow))?;
        g.add_edge(ModelEdge::new(format!("rf_out_{i}"), format!("t{i}"), "agg", EdgeKind::EnsembleVote))?;
    }
    g.add_edge(ModelEdge::new("r_end", "agg", "out", EdgeKind::DataFlow))?;

    g.inputs.push(NodeId::new("in"));
    g.outputs.push(NodeId::new("out"));
    Ok(g)
}

/// Resolves a built-in model name to its [`ModelGraph`].
pub fn get_model(name: &str) -> Result<ModelGraph, ModelVizError> {
    match name.to_ascii_lowercase().as_str() {
        "resnet" | "resnet18" | "cnn" => build_resnet18(),
        "transformer" | "vit" => build_transformer(),
        "unet" | "u-net" => build_unet(),
        "gnn" | "gat" | "mpnn" => build_gnn(),
        "random-forest" | "rf" | "forest" | "sklearn" => build_random_forest(),
        other => Err(ModelVizError::InvalidInput(format!(
            "unknown built-in model '{other}' (expected: resnet, transformer, unet, gnn, random-forest)"
        ))),
    }
}

/// Names of all built-in showcase models.
pub const MODEL_NAMES: [&str; 5] = ["resnet", "transformer", "unet", "gnn", "random-forest"];
