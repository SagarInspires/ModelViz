"""Auto-dispatching adapter registry for PyTorch, scikit-learn, and ONNX."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..exceptions import ExtractionError
from ..ir import ModelIR


def _is_pytorch_module(model: Any) -> bool:
    cls = type(model)
    return any(
        b.__module__.startswith("torch.nn") and b.__name__ == "Module"
        for b in cls.__mro__
    )


def _is_sklearn_estimator(model: Any) -> bool:
    cls = type(model)
    return any(
        b.__module__.startswith("sklearn.") and b.__name__ == "BaseEstimator"
        for b in cls.__mro__
    )


def _is_onnx_model(model: Any) -> bool:
    if isinstance(model, (str, Path)) and str(model).lower().endswith(".onnx"):
        return True
    cls = type(model)
    return cls.__module__.startswith("onnx") and cls.__name__ == "ModelProto"


def _sniff_unsafe_binary(path: Path) -> str | None:
    """Checks file magic bytes so renamed pickle/PyTorch ZIP files cannot bypass extension checks."""
    try:
        if not path.is_file():
            return None
        with path.open("rb") as fh:
            head = fh.read(4)
    except OSError:
        return None
    if len(head) >= 2 and head[0] == 0x80 and head[1] in {0x02, 0x03, 0x04, 0x05}:
        return "pickle binary stream (magic bytes 0x80 0x02-0x05)"
    if head == b"PK\x03\x04":
        return "ZIP archive (likely PyTorch pickle checkpoint)"
    return None


def extract_model(
    model: Any,
    *,
    input_shape: tuple[int, ...] | None = None,
) -> ModelIR:
    """Dispatches ``model`` to the matching framework adapter."""
    if isinstance(model, (str, Path)):
        p = Path(model)
        suffix = p.suffix.lower()
        if suffix in {".pt", ".pth", ".pkl", ".pickle"}:
            raise ExtractionError(
                f"Refusing to deserialize '{suffix}' file directly because pickle-based "
                "checkpoints can execute arbitrary code. Instantiate your trusted model class "
                "in Python, load weights safely with `torch.load(..., weights_only=True, "
                "map_location='cpu')` (or prefer `safetensors`), and pass the model object to ModelViz."
            )
        reason = _sniff_unsafe_binary(p)
        if reason is not None:
            raise ExtractionError(
                f"Refusing to load '{p.name}': detected {reason}. "
                "Renaming a pickle checkpoint does not make it safe to deserialize."
            )

    if _is_pytorch_module(model):
        from .pytorch import extract_pytorch_model

        return extract_pytorch_model(model, input_shape=input_shape)

    if _is_sklearn_estimator(model):
        from .sklearn import extract_sklearn_model

        return extract_sklearn_model(model)

    if _is_onnx_model(model):
        from .onnx import extract_onnx_model

        return extract_onnx_model(model)

    raise ExtractionError(
        f"Unsupported model type '{type(model).__module__}.{type(model).__name__}'. "
        "Supported: PyTorch nn.Module, scikit-learn BaseEstimator/Pipeline, ONNX ModelProto/.onnx path."
    )
