"""ModelViz 0.9.12 — Independent Real-World Architecture Fidelity Validation Corpus.

Compares extracted ModelIR, parameter counts, residual/skip topology, collapsed
stage overview preservation, render latency, SVG XML validity, and byte-for-byte
determinism against real torchvision models (randomly initialized, zero downloads).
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
import torchvision
import torchvision.models as M

import modelviz
from modelviz.adapters.pytorch import extract_pytorch_model
from modelviz.analysis.overview import collapse_to_stage_overview
from modelviz.backend import render_ir_via_rust


def _check_optional(mod: str) -> str | None:
    try:
        m = __import__(mod)
        return getattr(m, "__version__", "installed")
    except ImportError:
        return None


def main() -> int:
    models_spec = [
        ("resnet18", "torchvision (random init)", lambda: M.resnet18(weights=None).eval(), (1, 3, 224, 224)),
        ("resnet50", "torchvision (random init)", lambda: M.resnet50(weights=None).eval(), (1, 3, 224, 224)),
        ("vgg16", "torchvision (random init)", lambda: M.vgg16(weights=None).eval(), (1, 3, 224, 224)),
        ("mobilenet_v2", "torchvision (random init)", lambda: M.mobilenet_v2(weights=None).eval(), (1, 3, 224, 224)),
        ("efficientnet_b0", "torchvision (random init)", lambda: M.efficientnet_b0(weights=None).eval(), (1, 3, 224, 224)),
        ("vit_b_16", "torchvision (random init)", lambda: M.vit_b_16(weights=None).eval(), (1, 3, 224, 224)),
        ("deeplabv3_resnet50", "torchvision (random init)", lambda: M.segmentation.deeplabv3_resnet50(weights=None, weights_backbone=None).eval(), (1, 3, 128, 128)),
    ]

    results: list[dict] = []
    for name, source, builder, shape in models_spec:
        print(f"Testing {name}...", flush=True)
        try:
            model = builder()
            true_total = sum(p.numel() for p in model.parameters())
            true_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

            t0 = time.perf_counter()
            ir = extract_pytorch_model(model, input_shape=shape)
            extract_ms = (time.perf_counter() - t0) * 1000.0

            ir_dict = ir.to_dict()
            ir_total = sum(n.params.total for n in ir.nodes)
            ir_train = sum(n.params.trainable for n in ir.nodes)
            residual_edges = sum(1 for e in ir.edges if e.kind == "residual_skip")
            unresolved_edges = sum(1 for e in ir.edges if e.label == "unresolved")
            concat_nodes = sum(1 for n in ir.nodes if n.op_type == "concat")
            add_nodes = sum(1 for n in ir.nodes if n.op_type == "add")
            flops_nodes = sum(1 for n in ir.nodes if isinstance(n.extra.get("execution"), dict) and n.extra["execution"].get("flops") is not None)

            t1 = time.perf_counter()
            ov_ir = collapse_to_stage_overview(ir)
            ov_ms = (time.perf_counter() - t1) * 1000.0
            ov_dict = ov_ir.to_dict() if hasattr(ov_ir, "to_dict") else ov_ir
            ov_total = sum(n.get("params", {}).get("total", 0) for n in ov_dict.get("nodes", []))

            t2 = time.perf_counter()
            svg1 = render_ir_via_rust(ov_dict, style="atlas")
            render_ms = (time.perf_counter() - t2) * 1000.0
            svg2 = render_ir_via_rust(ov_dict, style="atlas")
            ET.fromstring(svg1)
            deterministic = (svg1 == svg2)

            rec = {
                "model": name,
                "source": source,
                "input_shape": list(shape),
                "extraction_mode": ir.provenance.extraction_mode,
                "true_params": true_total,
                "ir_params": ir_total,
                "params_exact": ir_total == true_total,
                "trainable_exact": ir_train == true_train,
                "overview_params": ov_total,
                "overview_params_exact": ov_total == true_total,
                "nodes": len(ir.nodes),
                "edges": len(ir.edges),
                "overview_nodes": len(ov_dict.get("nodes", [])),
                "overview_edges": len(ov_dict.get("edges", [])),
                "residual_skip_edges": residual_edges,
                "unresolved_edges": unresolved_edges,
                "add_nodes": add_nodes,
                "concat_nodes": concat_nodes,
                "flops_covered_nodes": flops_nodes,
                "extract_ms": round(extract_ms, 1),
                "overview_ms": round(ov_ms, 2),
                "render_ms": round(render_ms, 1),
                "svg_bytes": len(svg1.encode("utf-8")),
                "xml_valid": True,
                "deterministic": deterministic,
            }
            results.append(rec)
            print(
                f"  OK {name:<18s} | mode={rec['extraction_mode']:<25s} | "
                f"params={ir_total:>11,d}/{true_total:>11,d} ({'EXACT' if rec['params_exact'] else 'DIFF!'}) | "
                f"ov={rec['overview_nodes']:2d}n/{rec['overview_edges']:2d}e | "
                f"skips={residual_edges:2d} unres={unresolved_edges:2d} | det={deterministic}",
                flush=True,
            )
        except Exception as exc:
            results.append({"model": name, "source": source, "error": f"{type(exc).__name__}: {exc}"})
            print(f"  FAIL {name}: {type(exc).__name__}: {exc}", flush=True)

    payload = {
        "modelviz_version": modelviz.__version__,
        "frameworks": {
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "transformers": _check_optional("transformers"),
            "torch_geometric": _check_optional("torch_geometric"),
        },
        "external_beta_feedback_received": 0,
        "models": results,
    }
    out = ROOT / "figure_analysis" / "validation_0912_real_corpus.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
