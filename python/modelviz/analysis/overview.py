"""Hierarchical stage-level overview collapse preserving edge kinds, multiplicity,
internal shortcut counts, and verified residual-block classification.
"""

from __future__ import annotations

from ..ir import EdgeSpec, ModelIR, NodeSpec, ParameterStats


def collapse_to_stage_overview(ir: ModelIR, *, max_nodes: int = 16) -> ModelIR:
    """Collapses large flat IR graphs into compact stage blocks without silently
    discarding internal shortcut semantics, distinct edge kinds, or edge multiplicity.

    Small graphs (``len(ir.nodes) <= max_nodes``) are returned unchanged.
    """
    if len(ir.nodes) <= max_nodes:
        return ir

    # Inherit stage key for ungrouped functional ops (e.g. FX `add`, `relu`) from their
    # predecessors when all predecessors share a single stage — prevents fake cycles like
    # stage_layer1 -> add -> stage_layer1!
    incoming_by_node: dict[str, list[EdgeSpec]] = {}
    for e in ir.edges:
        incoming_by_node.setdefault(e.target, []).append(e)

    def raw_stage_key(node: NodeSpec) -> str:
        if node.op_type in {"input", "output"}:
            return node.id
        if node.group:
            return node.group.split(".")[0]
        if "." in node.name:
            return node.name.split(".")[0]
        return node.name

    raw_keys: dict[str, str] = {n.id: raw_stage_key(n) for n in ir.nodes}
    io_ids = {n.id for n in ir.nodes if n.op_type in {"input", "output"}}
    resolved_keys: dict[str, str] = {}
    for n in ir.nodes:
        if n.group or n.op_type in {"input", "output"}:
            resolved_keys[n.id] = raw_keys[n.id]
        else:
            preds = [
                resolved_keys.get(e.source, raw_keys.get(e.source, ""))
                for e in incoming_by_node.get(n.id, ())
                if e.source not in io_ids
            ]
            pred_stages = {p for p in preds if p}
            if len(pred_stages) == 1:
                resolved_keys[n.id] = next(iter(pred_stages))
            else:
                resolved_keys[n.id] = raw_keys[n.id]

    stage_order: list[str] = []
    stage_nodes: dict[str, list[NodeSpec]] = {}
    # Use contiguous run keys so collapsing a DAG NEVER introduces a cycle!
    prev_run_key: str | None = None
    run_counter = 0
    for node in ir.nodes:
        base_key = resolved_keys[node.id]
        if base_key == prev_run_key and stage_order:
            key = stage_order[-1]
        else:
            run_counter += 1
            key = base_key if base_key not in stage_nodes else f"{base_key}_{run_counter}"
            stage_order.append(key)
            stage_nodes[key] = []
            prev_run_key = base_key
        stage_nodes[key].append(node)

    if len(stage_order) >= len(ir.nodes) - 2:
        return ir

    # Map original node IDs -> stage IDs
    node_to_stage: dict[str, str] = {}
    for key, members in stage_nodes.items():
        sid = members[0].id if len(members) == 1 else f"stage_{key}"
        for m in members:
            node_to_stage[m.id] = sid

    # Track internal edges & residual shortcuts per stage (never silently discarded)
    internal_count: dict[str, int] = {k: 0 for k in stage_order}
    internal_residual: dict[str, int] = {k: 0 for k in stage_order}
    external_groups: dict[tuple[str, str, str], list[EdgeSpec]] = {}

    for e in ir.edges:
        src_s = node_to_stage.get(e.source)
        dst_s = node_to_stage.get(e.target)
        if not src_s or not dst_s:
            continue
        if src_s == dst_s:
            # Find stage key matching src_s
            for key in stage_order:
                sid = stage_nodes[key][0].id if len(stage_nodes[key]) == 1 else f"stage_{key}"
                if sid == src_s:
                    internal_count[key] += 1
                    if e.kind in {"residual_skip", "skip_concat"}:
                        internal_residual[key] += 1
                    break
        else:
            # Preserve distinct edge kinds between the same (src_stage, dst_stage) pair!
            external_groups.setdefault((src_s, dst_s, e.kind), []).append(e)

    new_nodes: list[NodeSpec] = []
    for key in stage_order:
        members = stage_nodes[key]
        if len(members) == 1:
            new_nodes.append(members[0])
            continue

        total_p = sum(m.params.total for m in members if not m.params.shared)
        train_p = sum(m.params.trainable for m in members if not m.params.shared)
        flops_vals = [
            int(m.extra["execution"]["flops"])
            for m in members
            if isinstance(m.extra.get("execution"), dict)
            and m.extra["execution"].get("flops") is not None
        ]
        has_verified_residual = internal_residual[key] > 0 or any(
            m.op_type == "add" and len(incoming_by_node.get(m.id, ())) >= 2
            for m in members
        )
        has_projection = any("downsample" in m.name.lower() for m in members)
        last_out = next((m.outputs for m in reversed(members) if m.outputs), [])
        first_in = next((m.inputs for m in members if m.inputs), [])
        op_type = "residual_block" if has_verified_residual else members[0].op_type

        desc_parts = [f"{len(members)} ops", f"{internal_count[key]} internal"]
        if internal_residual[key] > 0:
            desc_parts.append(f"{internal_residual[key]} skip")
        elif has_verified_residual:
            desc_parts.append("residual")
        if has_projection:
            desc_parts.append("proj")

        extra: dict[str, object] = {}
        if flops_vals:
            extra["execution"] = {"flops": sum(flops_vals)}

        meta = {
            "collapsed_ops": str(len(members)),
            "internal_edges": str(internal_count[key]),
            "internal_residual_edges": str(internal_residual[key]),
            "has_projection_shortcut": str(has_projection).lower(),
        }

        new_nodes.append(
            NodeSpec(
                id=f"stage_{key}",
                name=key,
                op=" · ".join(desc_parts),
                op_type=op_type,
                inputs=list(first_in),
                outputs=list(last_out),
                params=ParameterStats(total=total_p, trainable=train_p),
                coverage="verified"
                if all(m.coverage == "verified" for m in members)
                else "inferred",
                extra=extra,
                metadata=meta,
            )
        )

    new_edges: list[EdgeSpec] = []
    for idx, ((src, dst, kind), grouped) in enumerate(external_groups.items(), start=1):
        mult = len(grouped)
        if mult == 1:
            lbl = grouped[0].label
        else:
            base = grouped[0].label
            lbl = f"{base} (×{mult})" if base else f"×{mult}"
        new_edges.append(
            EdgeSpec(id=f"se{idx}", source=src, target=dst, kind=kind, label=lbl)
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
