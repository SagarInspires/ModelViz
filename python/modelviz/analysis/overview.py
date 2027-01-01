"""Hierarchical stage-level overview collapse for readable publication plates."""

from __future__ import annotations

from ..ir import EdgeSpec, ModelIR, NodeSpec, ParameterStats


def collapse_to_stage_overview(ir: ModelIR, *, max_nodes: int = 16) -> ModelIR:
    """Collapses large flat IR graphs (e.g. 68-node ResNet-18) into compact stage blocks
    preserving exact total parameters, FLOPs, output shapes, and residual skip markers.

    Small graphs (``len(ir.nodes) <= max_nodes``) are returned unchanged.
    """
    if len(ir.nodes) <= max_nodes:
        return ir

    # Group consecutive nodes by their top-level module prefix (e.g., layer1, layer2, ...)
    def stage_key(node: NodeSpec) -> str:
        if node.op_type in {"input", "output"}:
            return node.id
        if node.group:
            return node.group.split(".")[0]
        if "." in node.name:
            return node.name.split(".")[0]
        return node.name

    stage_order: list[str] = []
    stage_nodes: dict[str, list[NodeSpec]] = {}
    for node in ir.nodes:
        key = stage_key(node)
        if key not in stage_nodes:
            stage_order.append(key)
            stage_nodes[key] = []
        stage_nodes[key].append(node)

    # Only collapse if grouping meaningfully shrinks the diagram
    if len(stage_order) >= len(ir.nodes) - 2:
        return ir

    new_nodes: list[NodeSpec] = []
    for key in stage_order:
        members = stage_nodes[key]
        if len(members) == 1:
            new_nodes.append(members[0])
            continue

        total_p = sum(m.params.total for m in members if not m.params.shared)
        train_p = sum(m.params.trainable for m in members if not m.params.shared)
        flops = sum(
            int(m.extra.get("execution", {}).get("flops", 0))
            for m in members
            if isinstance(m.extra.get("execution"), dict)
        )
        has_skip = any(m.op_type == "add" for m in members)
        last_out = next((m.outputs for m in reversed(members) if m.outputs), [])
        first_in = next((m.inputs for m in members if m.inputs), [])
        op_type = "residual_block" if has_skip else members[0].op_type
        label = f"{len(members)} ops" + (" · residual" if has_skip else "")

        extra: dict[str, object] = {}
        if flops > 0:
            extra["execution"] = {"flops": flops}

        new_nodes.append(
            NodeSpec(
                id=f"stage_{key}",
                name=key,
                op=label,
                op_type=op_type,
                inputs=list(first_in),
                outputs=list(last_out),
                params=ParameterStats(total=total_p, trainable=train_p),
                coverage="verified"
                if all(m.coverage == "verified" for m in members)
                else "inferred",
                extra=extra,
            )
        )

    # Map original node IDs -> stage IDs
    node_to_stage: dict[str, str] = {}
    for key, members in stage_nodes.items():
        sid = members[0].id if len(members) == 1 else f"stage_{key}"
        for m in members:
            node_to_stage[m.id] = sid

    new_edges: list[EdgeSpec] = []
    seen_pairs: set[tuple[str, str]] = set()
    edge_idx = 0
    for e in ir.edges:
        src = node_to_stage.get(e.source)
        dst = node_to_stage.get(e.target)
        if not src or not dst or src == dst:
            continue
        if (src, dst) in seen_pairs:
            continue
        seen_pairs.add((src, dst))
        edge_idx += 1
        new_edges.append(
            EdgeSpec(id=f"se{edge_idx}", source=src, target=dst, kind=e.kind, label=e.label)
        )

    return ModelIR(
        name=f"{ir.name} (Overview)",
        family=ir.family,
        description=f"Stage-level overview collapsed from {len(ir.nodes)} extracted nodes",
        nodes=new_nodes,
        edges=new_edges,
        inputs=[node_to_stage.get(i, i) for i in ir.inputs],
        outputs=[node_to_stage.get(o, o) for o in ir.outputs],
        provenance=ir.provenance,
    )
