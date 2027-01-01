"""ModelViz 0.9.3 — Real & Representative Cross-Architecture Atlas Validation."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import torch
import torch.nn as nn
import torchvision.models as M

import modelviz
from modelviz.analysis.png_export import svg_to_png_bytes
from modelviz.analysis.quality import evaluate_svg_quality


class RepUNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU())
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = nn.Sequential(nn.Conv2d(16, 32, 3, padding=1), nn.ReLU())
        self.pool2 = nn.MaxPool2d(2)
        self.bottleneck = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1), nn.ReLU())
        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec2 = nn.Sequential(nn.Conv2d(64 + 32, 32, 3, padding=1), nn.ReLU())
        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec1 = nn.Sequential(nn.Conv2d(32 + 16, 16, 3, padding=1), nn.ReLU())
        self.head = nn.Conv2d(16, 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


class RepTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Linear(32, 64)
        self.attn = nn.MultiheadAttention(64, num_heads=4, batch_first=True)
        self.norm1 = nn.LayerNorm(64)
        self.ffn = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64))
        self.norm2 = nn.LayerNorm(64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        a, _ = self.attn(h, h, h)
        h = self.norm1(h + a)
        return self.norm2(h + self.ffn(h))


class RepMultimodal(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.img_enc = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.txt_enc = nn.Sequential(nn.Linear(32, 16), nn.ReLU())
        self.fusion = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Single-tensor smoke shape proxy (image branch) + deterministic projection
        img_f = self.img_enc(x)
        txt_f = self.txt_enc(torch.zeros(x.shape[0], 32, device=x.device, dtype=x.dtype))
        return self.fusion(torch.cat([img_f, txt_f], dim=1))


def main() -> int:
    out_dir = ROOT / "examples" / "atlas_v093"
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = [
        ("resnet18", "torchvision", M.resnet18(weights=None).eval(), torch.randn(1, 3, 224, 224)),
        ("resnet50", "torchvision", M.resnet50(weights=None).eval(), torch.randn(1, 3, 224, 224)),
        ("vgg16", "torchvision", M.vgg16(weights=None).eval(), torch.randn(1, 3, 224, 224)),
        ("mobilenet_v2", "torchvision", M.mobilenet_v2(weights=None).eval(), torch.randn(1, 3, 224, 224)),
        ("unet_rep", "representative_pytorch", RepUNet().eval(), torch.randn(1, 1, 64, 64)),
        ("transformer_rep", "representative_pytorch", RepTransformer().eval(), torch.randn(1, 16, 32)),
        ("multimodal_rep", "representative_pytorch", RepMultimodal().eval(), torch.randn(1, 3, 32, 32)),
    ]

    results = []
    for name, source, model, x in cases:
        true_params = sum(p.numel() for p in model.parameters())
        t0 = time.perf_counter()
        try:
            rep = modelviz.draw(model, input_data=x, style="atlas")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            svg = rep.svg if hasattr(rep, "svg") else str(rep)
            svg_path = out_dir / f"{name}_atlas.svg"
            svg_path.write_text(svg, encoding="utf-8")
            q = evaluate_svg_quality(svg)
            if name in ("unet_rep", "transformer_rep", "multimodal_rep"):
                (out_dir / f"{name}_atlas.png").write_bytes(svg_to_png_bytes(svg, scale=1.5))
            results.append({
                "model": name,
                "source": source,
                "extraction_status": "ok",
                "true_params": true_params,
                "svg_bytes": len(svg.encode("utf-8")),
                "render_ms": round(elapsed_ms, 1),
                "quality_score": q.score,
                "width": q.width,
                "height": q.height,
                "min_font_size": q.min_font_size,
                "verified_checks": q.verified_checks,
                "warnings": q.warnings,
            })
            print(f"  {name:<18s} ({source:<22s}): {true_params:>12,d} params | {elapsed_ms:6.1f} ms | {len(svg):>6d} B | q={q.score}", flush=True)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            results.append({
                "model": name,
                "source": source,
                "extraction_status": f"error: {type(exc).__name__}: {exc}",
                "true_params": true_params,
                "render_ms": round(elapsed_ms, 1),
            })
            print(f"  {name:<18s} ERROR: {exc}", flush=True)

    # Render built-in Rust GNN showcase via CLI? Use Python IR graph directly for GNN glyph verification
    gnn_graph = {
        "schema_version": "1.0",
        "name": "GNN Message-Passing Network",
        "framework": "representative",
        "family": "gnn",
        "provenance": "observed",
        "nodes": [
            {"id": "n0", "name": "Node Features", "op": {"type": "input"}, "inputs": [], "outputs": [{"name": "X", "dtype": "float32", "shape": {"dims": ["N", 64]}}], "params": {"total": 0, "trainable": 0}},
            {"id": "n1", "name": "GCN Conv 1", "op": {"type": "graph_conv", "in_features": 64, "out_features": 128}, "inputs": [], "outputs": [{"name": "H1", "dtype": "float32", "shape": {"dims": ["N", 128]}}], "params": {"total": 8320, "trainable": 8320}},
            {"id": "n2", "name": "ReLU", "op": {"type": "activation", "kind": "relu"}, "inputs": [], "outputs": [], "params": {"total": 0, "trainable": 0}},
            {"id": "n3", "name": "GCN Conv 2", "op": {"type": "graph_conv", "in_features": 128, "out_features": 64}, "inputs": [], "outputs": [{"name": "H2", "dtype": "float32", "shape": {"dims": ["N", 64]}}], "params": {"total": 8256, "trainable": 8256}},
            {"id": "n4", "name": "Global Mean Pool", "op": {"type": "pooling", "kind": "avg", "kernel": [1, 1], "stride": [1, 1]}, "inputs": [], "outputs": [], "params": {"total": 0, "trainable": 0}},
            {"id": "n5", "name": "Graph Logits", "op": {"type": "output"}, "inputs": [], "outputs": [{"name": "y", "dtype": "float32", "shape": {"dims": [1, 2]}}], "params": {"total": 0, "trainable": 0}},
        ],
        "edges": [
            {"id": "e0", "source": "n0", "target": "n1", "kind": "data_flow"},
            {"id": "e1", "source": "n1", "target": "n2", "kind": "data_flow"},
            {"id": "e2", "source": "n2", "target": "n3", "kind": "data_flow"},
            {"id": "e3", "source": "n3", "target": "n4", "kind": "data_flow"},
            {"id": "e4", "source": "n4", "target": "n5", "kind": "data_flow"},
        ],
        "groups": [],
    }
    from modelviz.backend import render_ir_via_rust
    gnn_svg = render_ir_via_rust(gnn_graph, style="atlas")
    (out_dir / "gnn_glyph_atlas.svg").write_text(gnn_svg, encoding="utf-8")
    (out_dir / "gnn_glyph_atlas.png").write_bytes(svg_to_png_bytes(gnn_svg, scale=2.0))
    q_gnn = evaluate_svg_quality(gnn_svg)
    results.append({
        "model": "gnn_ir_showcase",
        "source": "ir_representative (torch_geometric not installed)",
        "extraction_status": "ok",
        "true_params": 16576,
        "svg_bytes": len(gnn_svg.encode("utf-8")),
        "quality_score": q_gnn.score,
        "verified_checks": q_gnn.verified_checks,
        "warnings": q_gnn.warnings,
    })
    print(f"  gnn_ir_showcase    : {len(gnn_svg):>6d} B | q={q_gnn.score}", flush=True)

    (ROOT / "figure_analysis" / "atlas_validation_093.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
