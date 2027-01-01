//! Architecture-aware automatic layout engine for ModelViz.

#![forbid(unsafe_code)]

pub mod scene;

use std::collections::{BTreeMap, HashMap};

use modelviz_core::{
    EdgeKind, ModelFamily, ModelGraph, ModelNode, NodeId, OpKind,
};
pub use scene::{NodeGlyph, PositionedGroup, PositionedNode, RoutedEdge, SceneLayout};

/// Configuration knobs controlling node sizing and spacing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayoutConfig {
    /// Horizontal gap between adjacent layers.
    pub layer_gap_x: f64,
    /// Vertical gap between sibling nodes inside a layer.
    pub node_gap_y: f64,
    /// Padding around group bounding boxes.
    pub group_padding: f64,
    /// Outer canvas padding.
    pub canvas_padding: f64,
    /// Top extra space reserved for elevated residual skip arcs.
    pub skip_lane_height: f64,
}

impl Default for LayoutConfig {
    fn default() -> Self {
        Self {
            layer_gap_x: 78.0,
            node_gap_y: 42.0,
            group_padding: 20.0,
            canvas_padding: 56.0,
            skip_lane_height: 44.0,
        }
    }
}

/// Computes the deterministic visual glyph for a node operation.
#[must_use]
pub fn choose_glyph(op: &OpKind) -> NodeGlyph {
    match op {
        OpKind::Input | OpKind::Output => NodeGlyph::IoPill,
        OpKind::Conv2d { .. } | OpKind::ConvTranspose2d { .. } | OpKind::ResidualBlock { .. } => {
            NodeGlyph::FeatureMapBlock
        }
        OpKind::MultiHeadAttention { .. } => NodeGlyph::AttentionBlock,
        OpKind::Add | OpKind::Concat { .. } => NodeGlyph::MergeSymbol,
        OpKind::DecisionTree { .. } => NodeGlyph::TreeCard,
        OpKind::MessagePassing { .. } => NodeGlyph::GraphCluster,
        _ => NodeGlyph::StandardCard,
    }
}

/// Computes default card dimensions `(width, height)` for a node operation.
#[must_use]
pub fn node_size(op: &OpKind) -> (f64, f64) {
    match op {
        OpKind::Input | OpKind::Output => (124.0, 56.0),
        OpKind::Add | OpKind::Concat { .. } => (58.0, 58.0),
        OpKind::MultiHeadAttention { .. } => (176.0, 88.0),
        OpKind::DecisionTree { .. } => (156.0, 82.0),
        OpKind::MessagePassing { .. } => (168.0, 82.0),
        OpKind::Conv2d { .. } | OpKind::ConvTranspose2d { .. } | OpKind::ResidualBlock { .. } => {
            (162.0, 84.0)
        }
        OpKind::Pool { .. } | OpKind::Upsample { .. } => (144.0, 68.0),
        OpKind::Activation { .. } | OpKind::Norm { .. } | OpKind::Dropout { .. } => (134.0, 60.0),
        _ => (154.0, 74.0),
    }
}

/// Computes a channel-based visual depth ratio (`0.0..=1.0`) for modern 3D blocks.
fn depth_ratio_for(node_map: &HashMap<&NodeId, &ModelNode>, node_id: &NodeId) -> f64 {
    let Some(&node) = node_map.get(node_id) else {
        return 0.25;
    };
    let channels = node
        .outputs
        .first()
        .and_then(|t| t.shape.visual_channels())
        .unwrap_or(64);
    let log_c = (channels.max(1) as f64).log2();
    (log_c / 10.0).clamp(0.18, 1.0)
}

/// Assigns longest-path topological layers ignoring cycle-allowing edges.
fn assign_layers(graph: &ModelGraph) -> BTreeMap<NodeId, usize> {
    let mut in_deg: BTreeMap<&NodeId, usize> = BTreeMap::new();
    let mut adj: BTreeMap<&NodeId, Vec<&NodeId>> = BTreeMap::new();
    for node in &graph.nodes {
        in_deg.insert(&node.id, 0);
    }
    for edge in &graph.edges {
        if edge.kind.allows_cycle() {
            continue;
        }
        if let Some(d) = in_deg.get_mut(&edge.target) {
            *d += 1;
            adj.entry(&edge.source).or_default().push(&edge.target);
        }
    }

    let mut queue: Vec<&NodeId> = graph
        .nodes
        .iter()
        .filter(|n| in_deg.get(&n.id).copied().unwrap_or(0) == 0)
        .map(|n| &n.id)
        .collect();

    let mut layers: BTreeMap<NodeId, usize> = BTreeMap::new();
    let mut head = 0usize;
    while head < queue.len() {
        let curr = queue[head];
        head += 1;
        let curr_layer = layers.get(curr).copied().unwrap_or(0);
        layers.entry(curr.clone()).or_insert(curr_layer);

        if let Some(neighbors) = adj.get(curr) {
            for &next in neighbors {
                let entry = layers.entry(next.clone()).or_insert(0);
                if curr_layer + 1 > *entry {
                    *entry = curr_layer + 1;
                }
                if let Some(d) = in_deg.get_mut(next) {
                    *d = d.saturating_sub(1);
                    if *d == 0 {
                        queue.push(next);
                    }
                }
            }
        }
    }

    for node in &graph.nodes {
        layers.entry(node.id.clone()).or_insert(0);
    }

    layers
}

/// Computes a full architecture-aware [`SceneLayout`] for a [`ModelGraph`].
#[must_use]
pub fn compute_layout(graph: &ModelGraph, cfg: LayoutConfig) -> SceneLayout {
    if graph.nodes.is_empty() {
        return SceneLayout {
            width: 320.0,
            height: 180.0,
            family: graph.family,
            nodes: Vec::new(),
            groups: Vec::new(),
            edges: Vec::new(),
        };
    }

    let node_map: HashMap<&NodeId, &ModelNode> =
        graph.nodes.iter().map(|n| (&n.id, n)).collect();
    match graph.family {
        ModelFamily::UNet => layout_unet(graph, &node_map, cfg),
        ModelFamily::Transformer => layout_layered(graph, &node_map, cfg, true),
        ModelFamily::ClassicalEnsemble => layout_layered(graph, &node_map, cfg, false),
        _ => layout_layered(graph, &node_map, cfg, false),
    }
}

/// Layered left-to-right layout with centered rows, group containers, and elevated skip arcs.
fn layout_layered(
    graph: &ModelGraph,
    node_map: &HashMap<&NodeId, &ModelNode>,
    cfg: LayoutConfig,
    is_transformer: bool,
) -> SceneLayout {
    let layers = assign_layers(graph);
    let max_layer = layers.values().copied().max().unwrap_or(0);

    let mut columns: Vec<Vec<&NodeId>> = vec![Vec::new(); max_layer + 1];
    for node in &graph.nodes {
        let l = layers.get(&node.id).copied().unwrap_or(0);
        if let Some(col) = columns.get_mut(l) {
            col.push(&node.id);
        }
    }

    // Compute per-column widths and total heights (O(N) via node_map)
    let col_widths: Vec<f64> = columns
        .iter()
        .map(|col| {
            col.iter()
                .filter_map(|id| node_map.get(id).copied())
                .map(|n| node_size(&n.op).0)
                .fold(0.0_f64, f64::max)
        })
        .collect();

    let col_heights: Vec<f64> = columns
        .iter()
        .map(|col| {
            let sum_h: f64 = col
                .iter()
                .filter_map(|id| node_map.get(id).copied())
                .map(|n| node_size(&n.op).1)
                .sum();
            let gaps = col.len().saturating_sub(1) as f64 * cfg.node_gap_y;
            sum_h + gaps
        })
        .collect();

    let max_col_h = col_heights.iter().copied().fold(0.0_f64, f64::max);
    let has_skip = graph
        .edges
        .iter()
        .any(|e| matches!(e.kind, EdgeKind::ResidualSkip | EdgeKind::SkipConcat));
    let top_reserve = if has_skip {
        cfg.canvas_padding + cfg.skip_lane_height
    } else {
        cfg.canvas_padding
    };
    let bottom_reserve = if is_transformer {
        cfg.canvas_padding + 38.0
    } else {
        cfg.canvas_padding
    };

    let mut positions: Vec<PositionedNode> = Vec::with_capacity(graph.nodes.len());
    let mut cursor_x = cfg.canvas_padding;

    for (layer_idx, col) in columns.iter().enumerate() {
        let col_w = col_widths[layer_idx];
        let col_h = col_heights[layer_idx];
        let mut cursor_y = top_reserve + (max_col_h - col_h) * 0.5;

        for id in col {
            if let Some(&node) = node_map.get(id) {
                let (w, h) = node_size(&node.op);
                let x = cursor_x + (col_w - w) * 0.5;
                let y = cursor_y;
                positions.push(PositionedNode {
                    id: node.id.clone(),
                    x,
                    y,
                    width: w,
                    height: h,
                    layer: layer_idx,
                    depth_ratio: depth_ratio_for(node_map, id),
                    glyph: choose_glyph(&node.op),
                });
                cursor_y += h + cfg.node_gap_y;
            }
        }
        cursor_x += col_w + cfg.layer_gap_x;
    }

    let width = (cursor_x - cfg.layer_gap_x + cfg.canvas_padding).max(400.0);
    let height = (top_reserve + max_col_h + bottom_reserve).max(240.0);

    let groups = compute_groups(graph, node_map, &positions, cfg.group_padding);
    let edges = route_edges(graph, &positions, false);

    SceneLayout {
        width,
        height,
        family: graph.family,
        nodes: positions,
        groups,
        edges,
    }
}

/// Symmetric U-shaped encoder-bottleneck-decoder layout for U-Net architectures.
fn layout_unet(
    graph: &ModelGraph,
    node_map: &HashMap<&NodeId, &ModelNode>,
    cfg: LayoutConfig,
) -> SceneLayout {
    let mut encoders: Vec<&NodeId> = Vec::new();
    let mut bottleneck: Vec<&NodeId> = Vec::new();
    let mut decoders: Vec<&NodeId> = Vec::new();
    let mut others: Vec<&NodeId> = Vec::new();

    for node in &graph.nodes {
        let role = node
            .group
            .as_ref()
            .and_then(|gid| graph.groups.iter().find(|g| &g.id == gid))
            .and_then(|g| g.role.as_deref());
        match role {
            Some("encoder") => encoders.push(&node.id),
            Some("bottleneck") => bottleneck.push(&node.id),
            Some("decoder") => decoders.push(&node.id),
            _ => others.push(&node.id),
        }
    }

    // Fallback to layered if graph doesn't annotate encoder/decoder roles
    if encoders.is_empty() || decoders.is_empty() {
        return layout_layered(graph, node_map, cfg, false);
    }

    let mut positions: Vec<PositionedNode> = Vec::with_capacity(graph.nodes.len());
    let left_x = cfg.canvas_padding + 32.0;
    let mid_x = left_x + 280.0;
    let right_x = mid_x + 280.0;
    let row_step = 114.0;
    let start_y = cfg.canvas_padding + 32.0;

    // Input node above encoder if present
    let mut enc_offset = 0usize;
    for id in &others {
        if let Some(&node) = node_map.get(id) {
            let (w, h) = node_size(&node.op);
            if matches!(node.op, OpKind::Input) {
                positions.push(PositionedNode {
                    id: node.id.clone(),
                    x: left_x + (162.0 - w) * 0.5,
                    y: start_y,
                    width: w,
                    height: h,
                    layer: 0,
                    depth_ratio: 0.2,
                    glyph: choose_glyph(&node.op),
                });
                enc_offset = 1;
            }
        }
    }

    for (i, id) in encoders.iter().enumerate() {
        if let Some(&node) = node_map.get(id) {
            let (w, h) = node_size(&node.op);
            let y = start_y + (i + enc_offset) as f64 * row_step;
            positions.push(PositionedNode {
                id: node.id.clone(),
                x: left_x + (162.0 - w) * 0.5,
                y,
                width: w,
                height: h,
                layer: i,
                depth_ratio: depth_ratio_for(node_map, id),
                glyph: choose_glyph(&node.op),
            });
        }
    }

    let bottom_row_y = start_y + (encoders.len() + enc_offset) as f64 * row_step;
    for (i, id) in bottleneck.iter().enumerate() {
        if let Some(&node) = node_map.get(id) {
            let (w, h) = node_size(&node.op);
            positions.push(PositionedNode {
                id: node.id.clone(),
                x: mid_x + (162.0 - w) * 0.5,
                y: bottom_row_y + i as f64 * 96.0,
                width: w,
                height: h,
                layer: encoders.len(),
                depth_ratio: 1.0,
                glyph: choose_glyph(&node.op),
            });
        }
    }

    // Decoders ascend from bottom-right to top-right
    let dec_count = decoders.len();
    for (i, id) in decoders.iter().enumerate() {
        if let Some(&node) = node_map.get(id) {
            let (w, h) = node_size(&node.op);
            let rev = dec_count.saturating_sub(1 + i);
            let y = start_y + (rev + enc_offset) as f64 * row_step;
            positions.push(PositionedNode {
                id: node.id.clone(),
                x: right_x + (162.0 - w) * 0.5,
                y,
                width: w,
                height: h,
                layer: encoders.len() + 1 + i,
                depth_ratio: depth_ratio_for(node_map, id),
                glyph: choose_glyph(&node.op),
            });
        }
    }

    // Output node above decoder
    for id in &others {
        if let Some(&node) = node_map.get(id) {
            let (w, h) = node_size(&node.op);
            if !matches!(node.op, OpKind::Input) {
                positions.push(PositionedNode {
                    id: node.id.clone(),
                    x: right_x + (162.0 - w) * 0.5,
                    y: start_y,
                    width: w,
                    height: h,
                    layer: encoders.len() + dec_count + 1,
                    depth_ratio: 0.25,
                    glyph: choose_glyph(&node.op),
                });
            }
        }
    }

    let max_x = positions
        .iter()
        .map(PositionedNode::right)
        .fold(0.0_f64, f64::max);
    let max_y = positions
        .iter()
        .map(PositionedNode::bottom)
        .fold(0.0_f64, f64::max);

    let width = max_x + cfg.canvas_padding + 32.0;
    let height = max_y + cfg.canvas_padding + 24.0;
    let groups = compute_groups(graph, node_map, &positions, cfg.group_padding);
    let edges = route_edges(graph, &positions, true);

    SceneLayout {
        width,
        height,
        family: graph.family,
        nodes: positions,
        groups,
        edges,
    }
}

/// Computes padded bounding boxes for each group in O(N + G) time.
fn compute_groups(
    graph: &ModelGraph,
    node_map: &HashMap<&NodeId, &ModelNode>,
    positions: &[PositionedNode],
    padding: f64,
) -> Vec<PositionedGroup> {
    let mut by_group: HashMap<&modelviz_core::GroupId, Vec<&PositionedNode>> = HashMap::new();
    for pn in positions {
        if let Some(gid) = node_map.get(&pn.id).and_then(|n| n.group.as_ref()) {
            by_group.entry(gid).or_default().push(pn);
        }
    }

    let mut out = Vec::new();
    for group in &graph.groups {
        let Some(members) = by_group.get(&group.id) else {
            continue;
        };
        let min_x = members.iter().map(|m| m.x).fold(f64::INFINITY, f64::min) - padding;
        let min_y = members.iter().map(|m| m.y).fold(f64::INFINITY, f64::min) - padding - 16.0;
        let max_x = members
            .iter()
            .map(|m| m.right())
            .fold(f64::NEG_INFINITY, f64::max)
            + padding;
        let max_y = members
            .iter()
            .map(|m| m.bottom())
            .fold(f64::NEG_INFINITY, f64::max)
            + padding;
        out.push(PositionedGroup {
            id: group.id.clone(),
            label: group.label.clone(),
            role: group.role.clone(),
            x: min_x,
            y: min_y,
            width: max_x - min_x,
            height: max_y - min_y,
        });
    }
    out
}

/// Routes cubic Bézier edges between positioned nodes, elevating skip arcs.
fn route_edges(
    graph: &ModelGraph,
    positions: &[PositionedNode],
    is_unet: bool,
) -> Vec<RoutedEdge> {
    let pos_map: BTreeMap<&NodeId, &PositionedNode> =
        positions.iter().map(|p| (&p.id, p)).collect();
    let mut out = Vec::with_capacity(graph.edges.len());

    let mut skip_lane_idx = 0usize;
    for edge in &graph.edges {
        let (Some(&src), Some(&dst)) = (pos_map.get(&edge.source), pos_map.get(&edge.target)) else {
            continue;
        };

        let (start, ctrl1, ctrl2, end, label_pos) = match edge.kind {
            EdgeKind::ResidualSkip => {
                let lift = 42.0 + (skip_lane_idx % 3) as f64 * 22.0;
                skip_lane_idx += 1;
                let s = (src.cx(), src.y);
                let e = (dst.cx(), dst.y);
                let peak_y = src.y.min(dst.y) - lift;
                let c1 = (s.0, peak_y);
                let c2 = (e.0, peak_y);
                let lbl = ((s.0 + e.0) * 0.5, peak_y + 10.0);
                (s, c1, c2, e, lbl)
            }
            EdgeKind::SkipConcat if is_unet => {
                let s = (src.right(), src.cy());
                let e = (dst.x, dst.cy());
                let dx = (e.0 - s.0).abs() * 0.35;
                let c1 = (s.0 + dx, s.1);
                let c2 = (e.0 - dx, e.1);
                let lbl = ((s.0 + e.0) * 0.5, (s.1 + e.1) * 0.5 - 8.0);
                (s, c1, c2, e, lbl)
            }
            EdgeKind::RecurrentState => {
                let s = (src.cx(), src.bottom());
                let e = (dst.cx(), dst.bottom());
                let dip_y = src.bottom().max(dst.bottom()) + 46.0;
                let c1 = (s.0, dip_y);
                let c2 = (e.0, dip_y);
                let lbl = ((s.0 + e.0) * 0.5, dip_y - 6.0);
                (s, c1, c2, e, lbl)
            }
            _ => {
                if is_unet && (src.cx() - dst.cx()).abs() < 40.0 {
                    // Vertical flow in U-Net encoder/decoder columns
                    if dst.y >= src.y {
                        let s = (src.cx(), src.bottom());
                        let e = (dst.cx(), dst.y);
                        let dy = (e.1 - s.1) * 0.5;
                        (s, (s.0, s.1 + dy), (e.0, e.1 - dy), e, ((s.0 + e.0) * 0.5 + 34.0, (s.1 + e.1) * 0.5))
                    } else {
                        let s = (src.cx(), src.y);
                        let e = (dst.cx(), dst.bottom());
                        let dy = (s.1 - e.1) * 0.5;
                        (s, (s.0, s.1 - dy), (e.0, e.1 + dy), e, ((s.0 + e.0) * 0.5 + 34.0, (s.1 + e.1) * 0.5))
                    }
                } else {
                    let s = (src.right(), src.cy());
                    let e = (dst.x, dst.cy());
                    let dx = ((e.0 - s.0).abs() * 0.45).max(24.0);
                    let c1 = (s.0 + dx, s.1);
                    let c2 = (e.0 - dx, e.1);
                    let lbl = ((s.0 + e.0) * 0.5, (s.1 + e.1) * 0.5 - 8.0);
                    (s, c1, c2, e, lbl)
                }
            }
        };

        let label = edge
            .label
            .clone()
            .or_else(|| edge.tensor.as_ref().map(|t| t.shape.compact_label()))
            .map(|txt| (label_pos, txt));

        out.push(RoutedEdge {
            source: edge.source.clone(),
            target: edge.target.clone(),
            kind: edge.kind,
            start,
            ctrl1,
            ctrl2,
            end,
            label,
        });
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use modelviz_core::{ModelEdge, ModelNode};

    #[test]
    fn computes_non_empty_layered_layout() {
        let mut g = ModelGraph::new("LayoutTest", ModelFamily::Cnn);
        assert!(g.add_node(ModelNode::new("in", "Input", OpKind::Input)).is_ok());
        assert!(g.add_node(ModelNode::new("c1", "Conv1", OpKind::Conv2d { kernel: (3, 3), stride: (1, 1), padding: (1, 1) })).is_ok());
        assert!(g.add_node(ModelNode::new("out", "Output", OpKind::Output)).is_ok());
        assert!(g.add_edge(ModelEdge::new("e1", "in", "c1", EdgeKind::DataFlow)).is_ok());
        assert!(g.add_edge(ModelEdge::new("e2", "c1", "out", EdgeKind::DataFlow)).is_ok());

        let layout = compute_layout(&g, LayoutConfig::default());
        assert_eq!(layout.nodes.len(), 3);
        assert_eq!(layout.edges.len(), 2);
        assert!(layout.width > 400.0);
        assert!(layout.height > 150.0);
    }
}
