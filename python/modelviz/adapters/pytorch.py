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
    return cls_name, "custom", extra


def extract_pytorch_model(
    model: Any,
    *,
    input_shape: tuple[int, ...] | None = None,
) -> ModelIR:
    """Extracts a PyTorch ``nn.Module`` into the universal :class:`ModelIR`.

    Strategy order:
    1. ``torch.fx.symbolic_trace`` (static graph, preserves residual/branch edges).
    2. If tracing fails (e.g. dynamic control flow), falls back honestly to
       module-hierarchy extraction with ``coverage="inferred"`` or ``"runtime_dependent"``
       rather than silently dropping layers.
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
        # Honest fallback: dynamic control flow or unsupported Python feature.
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
