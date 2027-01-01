"""PyTorch adapter supporting ``torch.fx`` symbolic tracing, ``torch.export``,
and honest module-hierarchy fallback with coverage reporting.

Requires optional dependency: ``pip install modelviz[pytorch]``.
"""

from __future__ import annotations

from typing import Any

from ..exceptions import ExtractionError
from ..ir import (
    EdgeSpec,
    GroupSpec,
    ModelIR,
    NodeSpec,
    ParameterStats,
    Provenance,
    TensorSpec,
)


def _infer_family(model: Any) -> str:
    name = type(model).__name__.lower()
    if "unet" in name or "u_net" in name:
        return "unet"
    if any(k in name for k in ("transformer", "vit", "bert", "gpt", "attention")):
        return "transformer"
    if any(k in name for k in ("gat", "gcn", "gnn", "mpnn", "sage")):
        return "gnn"
    if any(k in name for k in ("lstm", "gru", "rnn")):
        return "rnn"
    if any(k in name for k in ("resnet", "vgg", "mobilenet", "efficientnet", "cnn", "conv")):
        return "cnn"
    return "generic"


def _estimate_module_flops(
    mod: Any,
    out_shape: tuple[int, ...] | None,
    *,
    in_shape: tuple[int, ...] | None = None,
) -> int | None:
    """Estimates FLOPs using the explicit convention ``FLOPs = 2 * MACs`` (1 mul + 1 add).

    Excludes bias additions, normalization, pooling, and activations.
    Returns ``None`` for unsupported layers or unknown shapes (never fabricates).

    - ``Conv2d``: ``2 * B * C_out * H_out * W_out * (C_in / groups) * kH * kW``
    - ``ConvTranspose2d``: ``2 * B * C_in * H_in * W_in * (C_out / groups) * kH * kW``
      (exact input-based kernel multiplication count)
    - ``Linear``: ``2 * prod(leading_dims) * in_features * out_features``
    """
    cls_name = type(mod).__name__
    if cls_name == "Conv2d" and out_shape and len(out_shape) == 4:
        b, c_out, h_out, w_out = out_shape
        kh = mod.kernel_size[0] if isinstance(mod.kernel_size, tuple) else int(mod.kernel_size)
        kw = mod.kernel_size[1] if isinstance(mod.kernel_size, tuple) else int(mod.kernel_size)
        groups = max(int(getattr(mod, "groups", 1)), 1)
        c_in = int(mod.in_channels)
        macs = b * c_out * h_out * w_out * (c_in // groups) * kh * kw
        return int(2 * macs)
    if cls_name == "ConvTranspose2d" and in_shape and len(in_shape) == 4:
        b, c_in, h_in, w_in = in_shape
        kh = mod.kernel_size[0] if isinstance(mod.kernel_size, tuple) else int(mod.kernel_size)
        kw = mod.kernel_size[1] if isinstance(mod.kernel_size, tuple) else int(mod.kernel_size)
        groups = max(int(getattr(mod, "groups", 1)), 1)
        c_out = int(mod.out_channels)
        macs = b * c_in * h_in * w_in * (c_out // groups) * kh * kw
        return int(2 * macs)
    if cls_name == "Linear" and out_shape:
        tokens = 1
        for d in out_shape[:-1]:
            tokens *= max(int(d), 1)
        macs = tokens * int(mod.in_features) * int(mod.out_features)
        return int(2 * macs)
    return None


def _param_storage_key(p: Any) -> tuple[int, int, tuple[int, ...], tuple[int, ...]]:
    """Storage-aware identity key distinguishing tensor views, offsets, and strides."""
    try:
        storage_ptr = int(p.untyped_storage().data_ptr())
    except Exception:
        storage_ptr = int(p.data_ptr())
    return (
        storage_ptr,
        int(p.storage_offset()),
        tuple(int(d) for d in p.shape),
        tuple(int(s) for s in p.stride()),
    )


def _module_params(mod: Any, seen_ptrs: set[tuple[int, int, tuple[int, ...], tuple[int, ...]]]) -> ParameterStats:
    total = 0
    trainable = 0
    shared = False
    for p in mod.parameters(recurse=True):
        key = _param_storage_key(p)
        n = int(p.numel())
        if key in seen_ptrs:
            shared = True
        else:
            seen_ptrs.add(key)
            total += n
            if p.requires_grad:
                trainable += n
    return ParameterStats(total=total, trainable=trainable, shared=shared)


def _map_module_op(mod: Any) -> tuple[str, str, dict[str, Any]]:
    cls_name = type(mod).__name__
    extra: dict[str, Any] = {}
    if cls_name == "Conv2d":
        k = mod.kernel_size[0] if isinstance(mod.kernel_size, tuple) else int(mod.kernel_size)
        s = mod.stride[0] if isinstance(mod.stride, tuple) else int(mod.stride)
        p = mod.padding[0] if isinstance(mod.padding, tuple) else int(mod.padding)
        extra = {"kernel": k, "stride": s, "padding": p}
        return f"Conv2d k={k}x{k} s={s} p={p}", "conv2d", extra
    if cls_name == "ConvTranspose2d":
        k = mod.kernel_size[0] if isinstance(mod.kernel_size, tuple) else int(mod.kernel_size)
        s = mod.stride[0] if isinstance(mod.stride, tuple) else int(mod.stride)
        extra = {"kernel": k, "stride": s}
        return f"ConvT2d k={k}x{k} s={s}", "conv_transpose2d", extra
    if cls_name == "Linear":
        extra = {"in_features": int(mod.in_features), "out_features": int(mod.out_features)}
        return f"Linear {mod.in_features}→{mod.out_features}", "linear", extra
    if cls_name == "MultiheadAttention":
        heads = int(mod.num_heads)
        head_dim = int(mod.embed_dim) // max(heads, 1)
        extra = {"heads": heads, "head_dim": head_dim}
        return f"MHA ({heads} heads × {head_dim}d)", "mha", extra
    if cls_name in {"BatchNorm2d", "BatchNorm1d", "LayerNorm", "GroupNorm", "RMSNorm"}:
        return cls_name, "norm", extra
    if cls_name in {"ReLU", "GELU", "SiLU", "Sigmoid", "Tanh", "Softmax", "LeakyReLU"}:
        return cls_name, "activation", extra
    if "Pool" in cls_name:
        return cls_name, "pool", extra
    if cls_name in {"Dropout", "Dropout2d"}:
        bps = int(round(float(mod.p) * 10_000))
        return f"Dropout p={mod.p:.2f}", "dropout", {"rate_bps": bps}
    if cls_name in {"LSTM", "GRU", "RNN"}:
        return cls_name, "recurrent", extra
    if cls_name in {"Embedding"}:
        return f"Embedding ({mod.num_embeddings}×{mod.embedding_dim})", "embedding", extra
    if cls_name == "Flatten":
        return "Flatten", "flatten", extra
    # Optional PyTorch Geometric operators (zero top-level import; verified by module origin)
    mod_origin = getattr(type(mod), "__module__", "")
    if mod_origin.startswith("torch_geometric."):
        if cls_name == "GCNConv":
            in_c = getattr(mod, "in_channels", None)
            out_c = getattr(mod, "out_channels", None)
            extra = {
                "aggregation": "norm_sum",
                "in_channels": int(in_c) if isinstance(in_c, int) else in_c,
                "out_channels": int(out_c) if isinstance(out_c, int) else out_c,
                "normalize": bool(getattr(mod, "normalize", True)),
                "add_self_loops": getattr(mod, "add_self_loops", None),
                "cached": bool(getattr(mod, "cached", False)),
                "bias": getattr(mod, "bias", None) is not None,
            }
            lbl = f"GCNConv {in_c}->{out_c}" if in_c is not None and out_c is not None else "GCNConv"
            return lbl, "message_passing", extra
        if cls_name == "GATConv":
            in_c = getattr(mod, "in_channels", None)
            out_c = getattr(mod, "out_channels", None)
            heads = int(getattr(mod, "heads", 1))
            concat = bool(getattr(mod, "concat", True))
            mode = "concat" if concat else "avg"
            extra = {
                "aggregation": "attn",
                "in_channels": int(in_c) if isinstance(in_c, int) else in_c,
                "out_channels": int(out_c) if isinstance(out_c, int) else out_c,
                "heads": heads,
                "concat": concat,
                "dropout": float(getattr(mod, "dropout", 0.0)),
                "add_self_loops": bool(getattr(mod, "add_self_loops", True)),
                "edge_dim": getattr(mod, "edge_dim", None),
            }
            lbl = (
                f"GATConv {in_c}->{out_c} (h={heads}, {mode})"
                if in_c is not None and out_c is not None
                else f"GATConv (h={heads}, {mode})"
            )
            return lbl, "message_passing", extra
        if cls_name == "SAGEConv":
            in_c = getattr(mod, "in_channels", None)
            out_c = getattr(mod, "out_channels", None)
            aggr = str(getattr(mod, "aggr", "mean"))
            extra = {
                "aggregation": aggr,
                "in_channels": int(in_c) if isinstance(in_c, int) else in_c,
                "out_channels": int(out_c) if isinstance(out_c, int) else out_c,
                "normalize": bool(getattr(mod, "normalize", False)),
                "root_weight": bool(getattr(mod, "root_weight", True)),
                "project": bool(getattr(mod, "project", False)),
            }
            lbl = (
                f"SAGEConv {in_c}->{out_c} (aggr={aggr})"
                if in_c is not None and out_c is not None
                else f"SAGEConv (aggr={aggr})"
            )
            return lbl, "message_passing", extra
    return cls_name, "custom", extra


def _map_aten_op(target_str: str) -> tuple[str, str, str, dict[str, Any]]:
    """Maps an ATen exported op target string -> (label, op_type, coverage, extra)."""
    t = target_str.lower()
    if "scaled_dot_product_attention" in t:
        return "SDPA (fused)", "mha", "verified", {"heads": 1, "head_dim": 0, "fused": True}
    if ".linear" in t:
        return "Linear", "linear", "verified", {}
    if ".conv2d" in t:
        return "Conv2d", "conv2d", "verified", {}
    if ".embedding" in t:
        return "Embedding", "embedding", "verified", {}
    if "layer_norm" in t or "batch_norm" in t or "group_norm" in t or "rms_norm" in t:
        return t.split(".")[-2] if "." in t else "Norm", "norm", "verified", {}
    if ".add." in t or t.endswith(".add"):
        return "Add (+)", "add", "verified", {}
    if ".cat." in t or t.endswith(".cat"):
        return "Concat", "concat", "verified", {}
    if ".gelu" in t:
        return "GELU", "activation", "verified", {}
    if ".relu" in t:
        return "ReLU", "activation", "verified", {}
    if ".silu" in t:
        return "SiLU", "activation", "verified", {}
    if ".sigmoid" in t:
        return "Sigmoid", "activation", "verified", {}
    if ".tanh" in t:
        return "Tanh", "activation", "verified", {}
    if "softmax" in t:
        return "Softmax", "activation", "verified", {}
    if "dropout" in t:
        return "Dropout", "dropout", "verified", {}
    if "max_pool" in t or "avg_pool" in t or "adaptive_avg_pool" in t:
        return "Pool", "pool", "verified", {}
    short = target_str.split(".")[-2] if target_str.count(".") >= 2 else target_str
    return short, "custom", "inferred", {}


def _extract_via_torch_export(
    model: Any,
    sample_input: Any,
    ir: ModelIR,
    torch_mod: Any,
    seen_ptrs: set[tuple[int, int, tuple[int, ...], tuple[int, ...]]],
) -> bool:
    """Attempts Stage-2 extraction via ``torch.export.export``. Returns True on success."""
    if not hasattr(torch_mod, "export") or sample_input is None:
        return False
    args = sample_input if isinstance(sample_input, tuple) else (sample_input,)
    try:
        ep = torch_mod.export.export(model, args)
    except Exception:
        return False

    ir.provenance = Provenance(
        framework="pytorch",
        framework_version=getattr(torch_mod, "__version__", "unknown"),
        extraction_mode="torch_export",
    )
    ir.nodes.clear()
    ir.edges.clear()
    ir.groups.clear()
    ir.inputs.clear()
    ir.outputs.clear()

    sig = ep.graph_signature
    params_map: dict[str, str] = dict(getattr(sig, "inputs_to_parameters", {}))
    buffers_set: set[str] = set(getattr(sig, "inputs_to_buffers", {}).keys())
    lifted = set(params_map.keys()) | buffers_set
    named_params = dict(model.named_parameters())

    # Precompute ancestor sets (non-lifted) so residual_skip requires genuine diamond bypass evidence:
    # A binary add (a, b) is verified_residual ONLY when `bypass` is an ancestor of `main`
    # (bypass -> ... -> main AND bypass -> add), and neither input is a positional/embedding add.
    ancestors: dict[str, set[str]] = {}
    node_by_name: dict[str, Any] = {}
    for n in ep.graph.nodes:
        node_by_name[n.name] = n
        if n.op == "placeholder" and n.name in lifted:
            continue
        anc: set[str] = set()
        for a in n.all_input_nodes:
            if a.name in lifted:
                continue
            anc.add(a.name)
            anc.update(ancestors.get(a.name, ()))
        ancestors[n.name] = anc

    def _node_mod_path(n_obj: Any) -> str:
        ms = getattr(n_obj, "meta", {}).get("nn_module_stack")
        if isinstance(ms, dict) and ms:
            lv = list(ms.values())[-1]
            if isinstance(lv, tuple) and lv:
                return str(lv[0]).lower()
        return str(getattr(n_obj, "target", "")).lower()

    topo_index: dict[str, int] = {n.name: i for i, n in enumerate(ep.graph.nodes)}
    groups_added: set[str] = set()
    edge_idx = 0

    for fx_node in ep.graph.nodes:
        nid = fx_node.name
        if fx_node.op == "placeholder" and nid in lifted:
            continue

        out_specs: list[TensorSpec] = []
        val = fx_node.meta.get("val")
        if val is not None and hasattr(val, "shape"):
            try:
                sh = tuple(int(d) for d in val.shape)
                dt = str(getattr(val, "dtype", "float32")).replace("torch.", "")
                out_specs.append(TensorSpec(name=nid, shape=sh, dtype=dt))
            except Exception:
                pass

        if fx_node.op == "placeholder":
            ir.nodes.append(NodeSpec(id=nid, name=nid, op="Input", op_type="input", outputs=out_specs))
            ir.inputs.append(nid)
            continue

        if fx_node.op == "output":
            ir.nodes.append(NodeSpec(id=nid, name="Output", op="Output", op_type="output", inputs=out_specs))
            ir.outputs.append(nid)
            for arg in fx_node.all_input_nodes:
                if arg.name in lifted:
                    continue
                edge_idx += 1
                ir.edges.append(EdgeSpec(id=f"e{edge_idx}", source=arg.name, target=nid, kind="data_flow"))
            continue

        # Deepest module stack path gives readable group & name
        mod_path = ""
        mstack = fx_node.meta.get("nn_module_stack")
        if isinstance(mstack, dict) and mstack:
            last_val = list(mstack.values())[-1]
            if isinstance(last_val, tuple) and last_val:
                mod_path = str(last_val[0])
        group = mod_path.rsplit(".", 1)[0] if "." in mod_path else (mod_path or None)
        if group and group not in groups_added:
            groups_added.add(group)
            ir.groups.append(GroupSpec(id=group, label=group, role="block"))

        op_sig, op_type, cov, extra = _map_aten_op(str(fx_node.target))
        node_name = mod_path or op_sig

        # Attribute lifted parameters consumed directly by this node (deduplicated via seen_ptrs)
        p_total = 0
        p_train = 0
        p_shared = False
        for arg in fx_node.all_input_nodes:
            pname = params_map.get(arg.name)
            if pname is None:
                continue
            pobj = named_params.get(pname)
            if pobj is None:
                continue
            key = _param_storage_key(pobj)
            if key in seen_ptrs:
                p_shared = True
            else:
                seen_ptrs.add(key)
                n_el = int(pobj.numel())
                p_total += n_el
                if pobj.requires_grad:
                    p_train += n_el

        ir.nodes.append(
            NodeSpec(
                id=nid,
                name=node_name,
                op=op_sig,
                op_type=op_type,
                group=group,
                outputs=out_specs,
                params=ParameterStats(total=p_total, trainable=p_train, shared=p_shared),
                coverage=cov,
                extra=extra,
            )
        )

        real_args = [a.name for a in fx_node.all_input_nodes if a.name not in lifted]
        seen_args: set[str] = set()
        dedup_args: list[str] = []
        for a in real_args:
            if a not in seen_args:
                seen_args.add(a)
                dedup_args.append(a)

        skip_src: str | None = None
        edge_label: str | None = None
        if op_type == "add" and len(dedup_args) == 2:
            a0, a1 = dedup_args[0], dedup_args[1]
            mp0 = _node_mod_path(node_by_name.get(a0))
            mp1 = _node_mod_path(node_by_name.get(a1))
            is_pos_emb = any(
                k in mp0 or k in mp1
                for k in ("position_embedding", "pos_embedding", "pos_emb", "token_type_embedding")
            )
            if is_pos_emb:
                extra["add_role"] = "positional_embedding_add"
            elif a0 in ancestors.get(a1, ()):
                skip_src = a0
                edge_label = "residual"
                extra["add_role"] = "verified_residual"
            elif a1 in ancestors.get(a0, ()):
                skip_src = a1
                edge_label = "residual"
                extra["add_role"] = "verified_residual"
            else:
                extra["add_role"] = "unknown_add_role"
            # Record add_role on already-appended node extra
            ir.nodes[-1].extra = extra

        for src in dedup_args:
            edge_idx += 1
            is_res = skip_src is not None and src == skip_src
            kind = "residual_skip" if is_res else "data_flow"
            lbl = edge_label if is_res else None
            ir.edges.append(EdgeSpec(id=f"e{edge_idx}", source=src, target=nid, kind=kind, label=lbl))

    return True


def extract_pytorch_model(
    model: Any,
    *,
    input_shape: tuple[int, ...] | None = None,
    sample_input: Any = None,
) -> ModelIR:
    """Extracts a PyTorch ``nn.Module`` into the universal :class:`ModelIR`.

    Strategy order:
    1. ``torch.fx.symbolic_trace`` (static graph, preserves residual/branch edges).
    2. ``torch.export.export`` (when ``sample_input`` or ``input_shape`` is provided
       and FX fails, e.g. Hugging Face Transformers).
    3. Honest module-hierarchy fallback with ``unresolved`` fan-out/fan-in arcs.
    """
    try:
        import torch
        import torch.fx as fx
    except ImportError as exc:
        raise ExtractionError(
            "PyTorch is not installed. Install it with: pip install modelviz[pytorch]"
        ) from exc

    model_name = type(model).__name__
    family = _infer_family(model)
    modules = dict(model.named_modules())
    seen_ptrs: set[tuple[int, int, tuple[int, ...], tuple[int, ...]]] = set()

    ir = ModelIR(
        name=model_name,
        family=family,
        description="Extracted from PyTorch nn.Module",
        provenance=Provenance(
            framework="pytorch",
            framework_version=getattr(torch, "__version__", "unknown"),
            extraction_mode="static_fx",
        ),
    )

    try:
        traced = fx.symbolic_trace(model)
        # Optionally propagate tensor shapes on CPU without CUDA requirement
        if input_shape is not None:
            try:
                from torch.fx.passes.shape_prop import ShapeProp

                sample = torch.zeros(*input_shape, device="cpu")
                ShapeProp(traced).propagate(sample)
            except Exception:
                # Shape propagation is best-effort; graph structure remains valid
                pass

        edge_idx = 0
        groups_added: set[str] = set()
        # Topological order index for accurate main-path vs residual-skip classification
        topo_index: dict[str, int] = {n.name: i for i, n in enumerate(traced.graph.nodes)}
        # Map FX tuple-unpack getitem nodes emitted by MultiheadAttention -> MHA node id
        alias_map: dict[str, str] = {}
        mha_nids: set[str] = set()
        for fx_node in traced.graph.nodes:
            if fx_node.op == "call_module":
                mod = modules.get(str(fx_node.target))
                if mod is not None and type(mod).__name__ == "MultiheadAttention":
                    mha_nids.add(fx_node.name)

        for fx_node in traced.graph.nodes:
            nid = fx_node.name
            # Filter pure Python tuple-unpack artifacts from MultiheadAttention returns
            if (
                fx_node.op == "call_function"
                and getattr(fx_node.target, "__name__", "") == "getitem"
                and len(fx_node.all_input_nodes) == 1
                and fx_node.all_input_nodes[0].name in mha_nids
            ):
                alias_map[nid] = fx_node.all_input_nodes[0].name
                continue

            out_specs: list[TensorSpec] = []
            tmeta = fx_node.meta.get("tensor_meta")
            if tmeta is not None and hasattr(tmeta, "shape"):
                shape_tuple = tuple(int(d) for d in tmeta.shape)
                dtype_str = str(getattr(tmeta, "dtype", "float32")).replace("torch.", "")
                out_specs.append(TensorSpec(name=nid, shape=shape_tuple, dtype=dtype_str))

            if fx_node.op == "placeholder":
                ir.nodes.append(
                    NodeSpec(id=nid, name=nid, op="Input", op_type="input", outputs=out_specs)
                )
                ir.inputs.append(nid)
            elif fx_node.op == "output":
                ir.nodes.append(
                    NodeSpec(id=nid, name="Output", op="Output", op_type="output", inputs=out_specs)
                )
                ir.outputs.append(nid)
            elif fx_node.op == "call_module":
                target = str(fx_node.target)
                mod = modules.get(target)
                group = target.rsplit(".", 1)[0] if "." in target else None
                if group and group not in groups_added:
                    groups_added.add(group)
                    ir.groups.append(GroupSpec(id=group, label=group, role="block"))
                if mod is not None:
                    op_sig, op_type, extra = _map_module_op(mod)
                    params = _module_params(mod, seen_ptrs)
                    cov = "verified" if op_type != "custom" else "inferred"
                    out_shape = out_specs[0].shape if out_specs else None
                    in_shape: tuple[int, ...] | None = None
                    if fx_node.all_input_nodes:
                        in_meta = fx_node.all_input_nodes[0].meta.get("tensor_meta")
                        if in_meta is not None and hasattr(in_meta, "shape"):
                            in_shape = tuple(int(d) for d in in_meta.shape)
                    flops = _estimate_module_flops(mod, out_shape, in_shape=in_shape)
                    if flops is not None:
                        extra["execution"] = {"flops": flops}
                else:
                    op_sig, op_type, extra = target, "custom", {}
                    params = ParameterStats()
                    cov = "unresolved"
                ir.nodes.append(
                    NodeSpec(
                        id=nid,
                        name=target,
                        op=op_sig,
                        op_type=op_type,
                        group=group,
                        outputs=out_specs,
                        params=params,
                        coverage=cov,
                        extra=extra,
                    )
                )
            elif fx_node.op == "call_function":
                fn_name = getattr(fx_node.target, "__name__", str(fx_node.target))
                if fn_name in {"add", "iadd"}:
                    op_sig, op_type = "Add (⊕)", "add"
                elif fn_name in {"cat", "concat"}:
                    op_sig, op_type = "Concat", "concat"
                elif fn_name in {"relu", "gelu", "silu", "sigmoid", "tanh", "softmax"}:
                    op_sig, op_type = fn_name, "activation"
                else:
                    op_sig, op_type = fn_name, "custom"
                ir.nodes.append(
                    NodeSpec(
                        id=nid,
                        name=fn_name,
                        op=op_sig,
                        op_type=op_type,
                        outputs=out_specs,
                        coverage="verified",
                    )
                )
            elif fx_node.op == "get_attr":
                # Account for bare nn.Parameter attributes (e.g. ViT class_token, pos_embedding)
                target = str(fx_node.target)
                attr_obj: Any = model
                for part in target.split("."):
                    attr_obj = getattr(attr_obj, part, None)
                    if attr_obj is None:
                        break
                params = ParameterStats()
                op_sig = f"get_attr:{target}"
                op_type = "custom"
                cov = "unresolved"
                if isinstance(attr_obj, torch.nn.Parameter):
                    key = _param_storage_key(attr_obj)
                    n = int(attr_obj.numel())
                    if key in seen_ptrs:
                        params = ParameterStats(total=0, trainable=0, shared=True)
                    else:
                        seen_ptrs.add(key)
                        params = ParameterStats(
                            total=n,
                            trainable=n if attr_obj.requires_grad else 0,
                            shared=False,
                        )
                    op_sig = f"Parameter {tuple(int(d) for d in attr_obj.shape)}"
                    op_type = "embedding"
                    cov = "verified"
                ir.nodes.append(
                    NodeSpec(
                        id=nid,
                        name=target,
                        op=op_sig,
                        op_type=op_type,
                        outputs=out_specs,
                        params=params,
                        coverage=cov,
                    )
                )
            else:
                ir.nodes.append(
                    NodeSpec(
                        id=nid,
                        name=str(fx_node.target),
                        op=f"{fx_node.op}:{fx_node.target}",
                        op_type="custom",
                        outputs=out_specs,
                        coverage="unresolved",
                    )
                )

            # Resolve aliases (e.g. MHA tuple getitem -> MHA node) and deduplicate
            resolved_args: list[str] = []
            seen_args: set[str] = set()
            for arg in fx_node.all_input_nodes:
                src = alias_map.get(arg.name, arg.name)
                if src not in seen_args:
                    seen_args.add(src)
                    resolved_args.append(src)

            # For a 2-input add/iadd, ONLY the earlier (longer-span) branch is residual_skip;
            # the immediately preceding main-path branch remains data_flow.
            is_binary_add = (
                fx_node.op == "call_function"
                and getattr(fx_node.target, "__name__", "") in {"add", "iadd"}
                and len(resolved_args) == 2
            )
            skip_src: str | None = None
            if is_binary_add:
                i0 = topo_index.get(resolved_args[0], 0)
                i1 = topo_index.get(resolved_args[1], 0)
                if i0 != i1:
                    skip_src = resolved_args[0] if i0 < i1 else resolved_args[1]

            for src in resolved_args:
                edge_idx += 1
                kind = "residual_skip" if (skip_src is not None and src == skip_src) else "data_flow"
                ir.edges.append(
                    EdgeSpec(id=f"e{edge_idx}", source=src, target=nid, kind=kind)
                )

        return ir
    except Exception:
        # Stage 2: attempt torch.export.export when sample_input or float input_shape is available
        exp_sample = sample_input
        if exp_sample is None and input_shape is not None:
            try:
                exp_sample = torch.zeros(*input_shape, device="cpu")
            except Exception:
                exp_sample = None
        if exp_sample is not None and _extract_via_torch_export(model, exp_sample, ir, torch, seen_ptrs):
            return ir

        # Stage 3: Honest fallback: dynamic control flow or unsupported Python feature.
        # NEVER fabricate sequential edges between sibling submodules whose runtime
        # dependency order was not observed. Emit parallel unresolved fan-out/fan-in
        # from Input -> child -> Output and mark topology runtime_dependent.
        ir.provenance = Provenance(
            framework="pytorch",
            framework_version=getattr(torch, "__version__", "unknown"),
            extraction_mode="module_hierarchy_fallback",
        )
        ir.nodes.append(NodeSpec(id="input", name="Input", op="Input", op_type="input"))
        ir.inputs.append("input")
        edge_idx = 0
        children = list(model.named_children())
        if not children:
            # Bare leaf module (e.g. standalone nn.LSTM / nn.GRU / nn.RNN)
            children = [(type(model).__name__, model)]
        child_ids: list[str] = []
        for name, mod in children:
            op_sig, op_type, extra = _map_module_op(mod)
            params = _module_params(mod, seen_ptrs)
            nid = name.replace(".", "_")
            child_ids.append(nid)
            ir.nodes.append(
                NodeSpec(
                    id=nid,
                    name=name,
                    op=op_sig,
                    op_type=op_type,
                    params=params,
                    coverage="runtime_dependent",
                    extra=extra,
                )
            )
            edge_idx += 1
            ir.edges.append(
                EdgeSpec(id=f"e{edge_idx}", source="input", target=nid, kind="data_flow", label="unresolved")
            )
        ir.nodes.append(NodeSpec(id="output", name="Output", op="Output", op_type="output"))
        for cid in child_ids:
            edge_idx += 1
            ir.edges.append(
                EdgeSpec(id=f"e{edge_idx}", source=cid, target="output", kind="data_flow", label="unresolved")
            )
        ir.outputs.append("output")
        return ir
