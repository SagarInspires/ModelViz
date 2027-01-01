"""ONNX adapter inspecting ``ModelProto`` or ``.onnx`` files.

Requires optional dependency: ``pip install modelviz[onnx]``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..exceptions import ExtractionError
from ..ir import EdgeSpec, ModelIR, NodeSpec, ParameterStats, Provenance, TensorSpec

MAX_ONNX_FILE_BYTES = 256 * 1024 * 1024  # 256 MiB
MAX_ONNX_NODES = 50_000
MAX_ONNX_INIT_ELEMENTS = 500_000_000  # aggregate element cap across initializers


def extract_onnx_model(model_or_path: Any) -> ModelIR:
    """Extracts an ONNX model or ``.onnx`` file into :class:`ModelIR`."""
    try:
        import onnx
    except ImportError as exc:
        raise ExtractionError(
            "ONNX is not installed. Install it with: pip install modelviz[onnx]"
        ) from exc

    if isinstance(model_or_path, (str, Path)):
        path = Path(model_or_path)
        if not path.is_file():
            raise ExtractionError(f"ONNX file not found: {path.name}")
        size = path.stat().st_size
        if size > MAX_ONNX_FILE_BYTES:
            raise ExtractionError(
                f"ONNX file exceeds maximum allowed size ({MAX_ONNX_FILE_BYTES} bytes)"
            )
        proto = onnx.load(str(path), load_external_data=False)
    else:
        proto = model_or_path
    graph = proto.graph
    if len(graph.node) > MAX_ONNX_NODES:
        raise ExtractionError(
            f"ONNX graph exceeds maximum allowed nodes ({MAX_ONNX_NODES})"
        )

    ir = ModelIR(
        name=graph.name or "ONNXModel",
        family="generic",
        description=f"ONNX opset graph ({len(graph.node)} ops)",
        provenance=Provenance(
            framework="onnx",
            framework_version=getattr(onnx, "__version__", "unknown"),
            extraction_mode="onnx_proto",
        ),
    )

    initializer_sizes: dict[str, int] = {}
    agg_elements = 0
    for init in graph.initializer:
        count = 1
        for d in init.dims:
            dv = int(d)
            if dv < 0:
                raise ExtractionError(f"ONNX initializer '{init.name}' has negative dim {dv}")
            count *= dv
            if count > MAX_ONNX_INIT_ELEMENTS:
                raise ExtractionError(
                    f"ONNX initializer '{init.name}' exceeds element limit ({MAX_ONNX_INIT_ELEMENTS})"
                )
        agg_elements += count
        if agg_elements > MAX_ONNX_INIT_ELEMENTS:
            raise ExtractionError(
                f"ONNX aggregate initializers exceed element limit ({MAX_ONNX_INIT_ELEMENTS})"
            )
        initializer_sizes[init.name] = count

    producer: dict[str, str] = {}
    for inp in graph.input:
        if inp.name in initializer_sizes:
            continue
        dims = tuple(
            int(d.dim_value) if d.HasField("dim_value") else (d.dim_param or "?")
            for d in inp.type.tensor_type.shape.dim
        )
        nid = f"in_{inp.name}"
        ir.nodes.append(
            NodeSpec(
                id=nid,
                name=inp.name,
                op="Input",
                op_type="input",
                outputs=[TensorSpec(name=inp.name, shape=dims)],
            )
        )
        ir.inputs.append(nid)
        producer[inp.name] = nid

    edge_idx = 0
    for i, node in enumerate(graph.node):
        nid = node.name or f"{node.op_type}_{i}"
        params = sum(initializer_sizes.get(t, 0) for t in node.input)
        ir.nodes.append(
            NodeSpec(
                id=nid,
                name=node.op_type,
                op=node.op_type,
                op_type=node.op_type.lower(),
                params=ParameterStats(total=params, trainable=params),
                coverage="verified",
            )
        )
        for tname in node.input:
            if tname in producer:
                edge_idx += 1
                ir.edges.append(
                    EdgeSpec(id=f"e{edge_idx}", source=producer[tname], target=nid)
                )
        for tname in node.output:
            producer[tname] = nid

    for out in graph.output:
        oid = f"out_{out.name}"
        ir.nodes.append(NodeSpec(id=oid, name=out.name, op="Output", op_type="output"))
        ir.outputs.append(oid)
        if out.name in producer:
            edge_idx += 1
            ir.edges.append(
                EdgeSpec(id=f"e{edge_idx}", source=producer[out.name], target=oid)
            )

    return ir
