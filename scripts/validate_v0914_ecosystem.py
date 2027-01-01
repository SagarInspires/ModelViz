"""ModelViz 0.9.14 — Real Hugging Face Transformers & PyTorch Geometric Validation.

Constructs tiny randomly initialized models strictly from config (zero pretrained
weight downloads), extracts ModelViz IR, checks parameter reconciliation,
determinism, extraction mode, overview collapse, and writes examples/gallery_v0914/.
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
import transformers
from transformers import (
    BertConfig,
    BertForSequenceClassification,
    BertModel,
    DistilBertConfig,
    DistilBertModel,
    ViTConfig,
    ViTForImageClassification,
    ViTModel,
)

_PYG_ERROR: str | None = None
try:
    import torch_geometric
    from torch_geometric.nn import GATConv, GCNConv, SAGEConv

    _HAS_PYG = True
except Exception as exc:
    torch_geometric = None  # type: ignore[assignment]
    _HAS_PYG = False
    _PYG_ERROR = f"{type(exc).__name__}: {exc}"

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
        self.gat1 = GATConv(16, 8, heads=4)
        self.elu = nn.ELU()
        self.gat2 = GATConv(32, 4, heads=2, concat=False)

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
    gallery = ROOT / "examples" / "gallery_v0914"
    bert_cfg = BertConfig(
        vocab_size=512,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=64,
        num_labels=2,
    )
    vit_cfg = ViTConfig(
        image_size=64,
        patch_size=16,
        num_channels=3,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        num_labels=4,
    )
    dbert_cfg = DistilBertConfig(
        vocab_size=512,
        dim=64,
        n_layers=2,
        n_heads=4,
        hidden_dim=128,
        max_position_embeddings=64,
    )

    edge_index = torch.tensor([[0, 1, 1, 2, 2, 3, 3, 0], [1, 0, 2, 1, 3, 2, 0, 3]], dtype=torch.long)
    graph_x = torch.randn(4, 16)

    ids = torch.randint(0, 512, (1, 12))
    img = torch.randn(1, 3, 64, 64)
    specs = [
        ("transformers", "bert", BertModel(bert_cfg).eval(), (1, 12), lambda m: m(ids), ids),
        ("transformers", "bert_sequence_classification", BertForSequenceClassification(bert_cfg).eval(), (1, 12), lambda m: m(ids), ids),
        ("transformers", "vit", ViTModel(vit_cfg).eval(), (1, 3, 64, 64), lambda m: m(img), img),
        ("transformers", "vit_image_classification", ViTForImageClassification(vit_cfg).eval(), (1, 3, 64, 64), lambda m: m(img), img),
        ("transformers", "distilbert", DistilBertModel(dbert_cfg).eval(), (1, 12), lambda m: m(ids), ids),
    ]
    if _HAS_PYG:
        specs.extend([
            ("gnn", "gcn", RealGCN().eval(), (4, 16), lambda m: m(graph_x, edge_index), (graph_x, edge_index)),
            ("gnn", "gat", RealGAT().eval(), (4, 16), lambda m: m(graph_x, edge_index), (graph_x, edge_index)),
            ("gnn", "graphsage", RealGraphSAGE().eval(), (4, 16), lambda m: m(graph_x, edge_index), (graph_x, edge_index)),
        ])
    else:
        print(f"  [skip] PyTorch Geometric unavailable on torch {torch.__version__}: {_PYG_ERROR}", flush=True)

    summary: list[dict] = []
    for family_dir, name, model, shape, fwd, sample_in in specs:
        out = gallery / family_dir / name
        out.mkdir(parents=True, exist_ok=True)
        # Smoke forward pass
        with torch.no_grad():
            _ = fwd(model)

        true_params = sum(p.numel() for p in model.parameters())
        t0 = time.perf_counter()
        ir = extract_pytorch_model(model, input_shape=None, sample_input=sample_in)
        extract_ms = (time.perf_counter() - t0) * 1000.0
        ir_dict = ir.to_dict()
        ov_ir = collapse_to_stage_overview(ir)
        ov_dict = ov_ir.to_dict()

        ir_params = sum(n.params.total for n in ir.nodes)
        ov_params = sum(n.get("params", {}).get("total", 0) for n in ov_dict.get("nodes", []))
        val_ov = validate_ir_via_rust(ov_dict)
        svg_ov = render_ir_via_rust(ov_dict, style="atlas")
        svg_ov2 = render_ir_via_rust(ov_dict, style="atlas")
        svg_det = render_ir_via_rust(ir_dict, style="atlas")
        ET.fromstring(svg_ov)
        ET.fromstring(svg_det)

        (out / "overview.svg").write_text(svg_ov, encoding="utf-8")
        (out / "detailed.svg").write_text(svg_det, encoding="utf-8")

        rec = {
            "family": family_dir,
            "model": name,
            "class": type(model).__name__,
            "extraction_mode": ir.provenance.extraction_mode,
            "true_params": true_params,
            "ir_params": ir_params,
            "overview_params": ov_params,
            "params_exact": ir_params == true_params,
            "nodes": len(ir.nodes),
            "edges": len(ir.edges),
            "overview_nodes": len(ov_dict.get("nodes", [])),
            "overview_edges": len(ov_dict.get("edges", [])),
            "unresolved_edges": sum(1 for e in ir.edges if e.label == "unresolved"),
            "rust_errors": len(val_ov.get("errors", [])),
            "deterministic": svg_ov == svg_ov2,
            "extract_ms": round(extract_ms, 1),
            "overview_svg_bytes": len(svg_ov.encode("utf-8")),
            "detailed_svg_bytes": len(svg_det.encode("utf-8")),
            "xml_valid": True,
        }
        (out / "metadata.json").write_text(json.dumps({"model": name, "class": rec["class"], "input_shape": list(shape)}, indent=2), encoding="utf-8")
        (out / "validation.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        summary.append(rec)
        print(
            f"  {family_dir:<12s} {name:<28s} | {rec['extraction_mode']:<25s} | "
            f"params={ir_params:>7,d}/{true_params:>7,d} ({'EXACT' if rec['params_exact'] else 'DIFF'}) | "
            f"n={rec['nodes']:2d} unres={rec['unresolved_edges']:2d} det={rec['deterministic']}",
            flush=True,
        )

    payload = {
        "frameworks": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "torch_geometric": getattr(torch_geometric, "__version__", None) if _HAS_PYG else None,
            "torch_geometric_error": _PYG_ERROR,
        },
        "models": summary,
    }
    (gallery / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {gallery / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
