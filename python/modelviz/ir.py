"""Lightweight Python IR mirror matching ``modelviz-core`` JSON schema.

Python adapters construct these dataclasses; all validation, layout, SVG,
and interactive HTML rendering execute in the Rust core.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TensorSpec:
    """Tensor shape and element type specification."""

    name: str
    shape: tuple[int | str, ...]
    dtype: str = "f32"

    def shape_label(self) -> str:
        """Formats the shape as ``[1, 3, 224, 224]``."""
        return "[" + ", ".join(str(d) for d in self.shape) + "]"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "shape": self.shape_label(),
            "dtype": self.dtype,
        }


@dataclass(frozen=True)
class ParameterStats:
    """Parameter count and trainability metadata."""

    total: int = 0
    trainable: int = 0
    shared: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": int(self.total),
            "trainable": int(self.trainable),
            "shared": bool(self.shared),
        }


@dataclass
class NodeSpec:
    """Single operation node in the universal ModelViz IR."""

    id: str
    name: str
    op: str
    op_type: str = "custom"
    group: str | None = None
    inputs: list[TensorSpec] = field(default_factory=list)
    outputs: list[TensorSpec] = field(default_factory=list)
    params: ParameterStats = field(default_factory=ParameterStats)
    coverage: str = "verified"
    source_location: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "op": self.op,
            "op_type": self.op_type,
            "group": self.group,
            "coverage": self.coverage,
            "params": self.params.to_dict(),
            "inputs": [t.to_dict() for t in self.inputs],
            "outputs": [t.to_dict() for t in self.outputs],
        }
        if self.source_location:
            data["source_location"] = self.source_location
        if self.metadata:
            data["metadata"] = dict(self.metadata)
        for k, v in self.extra.items():
            data[k] = v
        return data


@dataclass(frozen=True)
class EdgeSpec:
    """Directed edge between two nodes."""

    id: str
    source: str
    target: str
    kind: str = "data_flow"
    label: str | None = None
    tensor: TensorSpec | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "source": self.source,
            "target": self.target,
            "kind": self.kind,
        }
        if self.label is not None:
            data["label"] = self.label
        if self.tensor is not None:
            data["tensor"] = self.tensor.to_dict()
        return data


@dataclass(frozen=True)
class GroupSpec:
    """Hierarchical subgraph container."""

    id: str
    label: str
    parent: str | None = None
    role: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "parent": self.parent,
            "role": self.role,
        }


@dataclass(frozen=True)
class Provenance:
    """Reproducibility provenance metadata."""

    framework: str
    framework_version: str
    extraction_mode: str
    tool_version: str = "0.2.0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "framework": self.framework,
            "framework_version": self.framework_version,
            "extraction_mode": self.extraction_mode,
            "tool_version": self.tool_version,
        }


@dataclass
class ModelIR:
    """Framework-independent IR handed off to the Rust core."""

    name: str
    family: str = "generic"
    description: str = ""
    groups: list[GroupSpec] = field(default_factory=list)
    nodes: list[NodeSpec] = field(default_factory=list)
    edges: list[EdgeSpec] = field(default_factory=list)
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    provenance: Provenance = field(
        default_factory=lambda: Provenance("python", "0.0.0", "manual")
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "family": self.family,
            "provenance": self.provenance.to_dict(),
            "groups": [g.to_dict() for g in self.groups],
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
        }
