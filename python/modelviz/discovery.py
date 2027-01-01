"""Input discovery, capability inspection, and explicit input validation for ModelViz."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .adapters import (
    _is_onnx_model,
    _is_pytorch_module,
    _is_sklearn_estimator,
    extract_model,
)
from .exceptions import ExtractionError


@dataclass(frozen=True)
class ModelInspection:
    """Structured report describing what inputs a model accepts and which
    ModelViz visualizations can be produced for it.
    """

    model_name: str
    framework: str
    framework_version: str
    model_family: str
    extraction_mode: str
    total_params: int
    trainable_params: int
    has_attention: bool
    has_conv2d: bool
    supported_visualizations: list[str] = field(default_factory=list)
    required_inputs: dict[str, str] = field(default_factory=dict)
    limitations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        """Formats a concise human-readable inspection summary."""
        lines = [
            f"ModelViz Inspection: {self.model_name}",
            f"  Framework       : {self.framework} ({self.framework_version})",
            f"  Family          : {self.model_family}",
            f"  Extraction mode : {self.extraction_mode}",
            f"  Parameters      : {self.total_params:,} ({self.trainable_params:,} trainable)",
            f"  Visualizations  : {', '.join(self.supported_visualizations)}",
            "  Required inputs :",
        ]
        for viz, req in self.required_inputs.items():
            lines.append(f"    - {viz:<22}: {req}")
        if self.limitations:
            lines.append("  Limitations     :")
            for lim in self.limitations:
                lines.append(f"    - {lim}")
        return "\n".join(lines)


def inspect_model(model: Any) -> ModelInspection:
    """Inspects a user-supplied model and reports supported visualizations & inputs."""
    ir = extract_model(model)
    total_params = sum(n.params.total for n in ir.nodes if not n.params.shared)
    trainable_params = sum(n.params.trainable for n in ir.nodes if not n.params.shared)

    has_attention = any(n.op_type == "mha" for n in ir.nodes)
    has_conv2d = any(n.op_type in {"conv2d", "conv_transpose2d"} for n in ir.nodes)
    limitations: list[str] = []

    if _is_pytorch_module(model):
        viz = ["architecture", "parameters", "tensor_flow", "activations"]
        reqs: dict[str, str] = {
            "architecture": "none (optional input_shape for static shapes)",
            "parameters": "none",
            "tensor_flow": "input_shape or input_data (CPU tensor)",
            "activations": "input_data (CPU tensor matching forward())",
        }
        if has_attention:
            viz.append("attention")
            reqs["attention"] = "input_data (CPU tensor for nn.MultiheadAttention)"
        else:
            limitations.append(
                "No nn.MultiheadAttention detected; fused SDPA/FlashAttention is not instrumented."
            )
        viz.extend(["saliency", "integrated_gradients"])
        reqs["saliency"] = "input_data (4D float NCHW tensor)"
        reqs["integrated_gradients"] = "input_data (4D float NCHW tensor)"

        if ir.provenance.extraction_mode != "static_fx":
            limitations.append(
                f"Static FX tracing fell back to '{ir.provenance.extraction_mode}' (dynamic control flow or recurrent leaf module)."
            )
    elif _is_sklearn_estimator(model):
        viz = ["architecture", "tensor_flow"]
        reqs = {
            "architecture": "none (fit estimator recommended for tree depths/leaves)",
            "tensor_flow": "none",
        }
        limitations.append(
            "Activations, attention, and gradient saliency do not apply to scikit-learn estimators."
        )
    elif _is_onnx_model(model):
        viz = ["architecture", "parameters", "tensor_flow"]
        reqs = {
            "architecture": "none (.onnx file path or ModelProto)",
            "parameters": "none (computed from ONNX initializers)",
            "tensor_flow": "none (uses graph input/output tensor metadata)",
        }
        limitations.append(
            "Runtime activations and gradient saliency require a PyTorch nn.Module."
        )
    else:
        raise ExtractionError(
            f"Unsupported model type '{type(model).__module__}.{type(model).__name__}'."
        )

    return ModelInspection(
        model_name=ir.name,
        framework=ir.provenance.framework,
        framework_version=ir.provenance.framework_version,
        model_family=ir.family,
        extraction_mode=ir.provenance.extraction_mode,
        total_params=total_params,
        trainable_params=trainable_params,
        has_attention=has_attention,
        has_conv2d=has_conv2d,
        supported_visualizations=viz,
        required_inputs=reqs,
        limitations=limitations,
    )


def describe_input_data(input_data: Any) -> dict[str, Any] | None:
    """Extracts shape/dtype/device metadata from ``input_data`` without modifying it."""
    if input_data is None:
        return None
    if hasattr(input_data, "shape"):
        return {
            "kind": type(input_data).__name__,
            "shape": [int(d) for d in input_data.shape],
            "dtype": str(getattr(input_data, "dtype", "unknown")),
            "device": str(getattr(input_data, "device", "cpu")),
        }
    if isinstance(input_data, (tuple, list)):
        return {
            "kind": type(input_data).__name__,
            "items": [describe_input_data(item) for item in input_data],
        }
    if isinstance(input_data, dict):
        return {
            "kind": "dict",
            "keys": {str(k): describe_input_data(v) for k, v in input_data.items()},
        }
    return {"kind": type(input_data).__name__, "value": str(input_data)[:64]}


def validate_input_data(model: Any, input_data: Any) -> None:
    """Validates user-supplied ``input_data``; never silently substitutes random tensors."""
    if input_data is None:
        return
    if _is_pytorch_module(model):
        try:
            import torch
        except ImportError as exc:
            raise ExtractionError("PyTorch is required to validate torch tensor inputs.") from exc
        if not torch.is_tensor(input_data) and not isinstance(input_data, (tuple, list, dict)):
            raise ExtractionError(
                f"Expected a torch.Tensor (or tuple/list/dict of tensors) for PyTorch model "
                f"'{type(model).__name__}', got {type(input_data).__name__}."
            )
        if torch.is_tensor(input_data) and input_data.device.type != "cpu":
            raise ExtractionError(
                f"ModelViz currently runs CPU-first extraction. Move input_data from "
                f"'{input_data.device}' to 'cpu' (e.g. input_data.cpu())."
            )
