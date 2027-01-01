"""ModelViz 0.9.15 — Real PyTorch Geometric GNN Validation (GCN, GAT, GraphSAGE).

Runs against actual torch_geometric layers (no pretrained downloads), checks
forward pass, ModelViz IR extraction mode, parameter reconciliation, Rust IR
validation, SVG XML validity, determinism, and saves examples/gallery_v0915/gnn/.
"""

from __future__ import annotations

import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import torch
import torch.nn as nn
import torch_geometric
from torch_geometric.nn import GATConv, GCNConv, SAGEConv

from modelviz.adapters.pytorch import extract_pytorch_model
from modelviz.analysis.overview import collapse_to_stage_overview
from modelviz.backend import render_ir_via_rust, validate_ir_via_rust


class RealGCN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = GCNConv(16, 32)
        self.relu = nn.ReLU()
        self.conv2 = GCNConv(32, 8)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.relu(self.conv1(x, edge_index)), edge_index)


class RealGAT(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gat1 = GATConv(16, 8, heads=4, concat=True)   # output: 32
        self.elu = nn.ELU()
        self.gat2 = GATConv(32, 4, heads=2, concat=False)  # averaged heads -> 4

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.gat2(self.elu(self.gat1(x, edge_index)), edge_index)


class RealGraphSAGE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.sage1 = SAGEConv(16, 32)
        self.relu = nn.ReLU()
        self.sage2 = SAGEConv(32, 8)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.sage2(self.relu(self.sage1(x, edge_index)), edge_index)


def main() -> int:
    torch.manual_seed(42)
    x = torch.randn(4, 16)
    edge_index = torch.tensor(
        [[0, 1, 1, 2, 2, 3, 3, 0], [1, 0, 2, 1, 3, 2, 0, 3]], dtype=torch.long
    )

    gallery = ROOT / "examples" / "gallery_v0915" / "gnn"
    gallery.mkdir(parents=True, exist_ok=True)

    specs = [
        ("gcn", RealGCN().eval()),
        ("gat", RealGAT().eval()),
        ("graphsage", RealGraphSAGE().eval()),
    ]
    summary: list[dict] = []
    for name, model in specs:
        out = gallery / name
        out.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            y = model(x, edge_index)

        true_params = sum(p.numel() for p in model.parameters())
        t0 = time.perf_counter()
        ir = extract_pytorch_model(model, input_shape=None)
        extract_ms = (time.perf_counter() - t0) * 1000.0
        ir_dict = ir.to_dict()
        ov_ir = collapse_to_stage_overview(ir)
        ov_dict = ov_ir.to_dict()

        ir_params = sum(n.params.total for n in ir.nodes)
        ov_params = sum(n.get("params", {}).get("total", 0) for n in ov_dict.get("nodes", []))
        val_det = validate_ir_via_rust(ir_dict)
        svg_det = render_ir_via_rust(ir_dict, style="atlas")
        svg_det2 = render_ir_via_rust(ir_dict, style="atlas")
        svg_ov = render_ir_via_rust(ov_dict, style="atlas")
        ET.fromstring(svg_det)
        ET.fromstring(svg_ov)

        (out / "detailed.svg").write_text(svg_det, encoding="utf-8")
        (out / "overview.svg").write_text(svg_ov, encoding="utf-8")

        rec = {
            "model": name,
            "class": type(model).__name__,
            "output_shape": list(y.shape),
            "extraction_mode": ir.provenance.extraction_mode,
            "true_params": true_params,
            "ir_params": ir_params,
            "overview_params": ov_params,
            "params_exact": ir_params == true_params,
            "nodes": len(ir.nodes),
            "edges": len(ir.edges),
            "node_names": [n.name for n in ir.nodes],
            "unresolved_edges": sum(1 for e in ir.edges if e.label == "unresolved"),
            "rust_errors": len(val_det.get("errors", [])),
            "deterministic": svg_det == svg_det2,
            "extract_ms": round(extract_ms, 1),
            "detailed_svg_bytes": len(svg_det.encode("utf-8")),
            "overview_svg_bytes": len(svg_ov.encode("utf-8")),
            "xml_valid": True,
        }
        (out / "validation.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        summary.append(rec)
        print(
            f"  {name:<12s} | out={list(y.shape)} | mode={rec['extraction_mode']:<25s} | "
            f"params={ir_params:>5,d}/{true_params:>5,d} ({'EXACT' if rec['params_exact'] else 'DIFF'}) | "
            f"n={rec['nodes']:2d} unres={rec['unresolved_edges']:2d} det={rec['deterministic']}",
            flush=True,
        )

    payload = {
        "torch": torch.__version__,
        "torch_geometric": torch_geometric.__version__,
        "python": sys.version.split()[0],
        "models": summary,
    }
    (gallery / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {gallery / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
