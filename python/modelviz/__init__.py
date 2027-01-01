"""ModelViz: typesafe, publication-grade visual representation engine for ML/DL models."""

from .api import (
    ModelReport,
    ResearchReport,
    compare,
    draw,
    research_report,
    validate,
    visualize,
)
from .discovery import ModelInspection, inspect_model as inspect
from .exceptions import (
    BackendError,
    ExtractionError,
    ModelVizError,
    ValidationError,
)
from .ir import (
    EdgeSpec,
    GroupSpec,
    ModelIR,
    NodeSpec,
    ParameterStats,
    Provenance,
    TensorSpec,
)

try:
    from importlib.metadata import PackageNotFoundError, version as _pkg_version

    __version__ = _pkg_version("modelviz")
except Exception:
    __version__ = "0.9.20"

__all__ = [
    "BackendError",
    "EdgeSpec",
    "ExtractionError",
    "GroupSpec",
    "ModelIR",
    "ModelInspection",
    "ModelReport",
    "ModelVizError",
    "NodeSpec",
    "ParameterStats",
    "Provenance",
    "ResearchReport",
    "TensorSpec",
    "ValidationError",
    "__version__",
    "compare",
    "draw",
    "inspect",
    "research_report",
    "validate",
    "visualize",
]
