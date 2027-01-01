"""Reproducible ModelViz external beta verification script.

Records environment versions, backend compatibility, parameter counts,
render timings, SVG sizes, and XML validity — never logs weights or input data.
"""

from __future__ import annotations

import json
import platform
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import modelviz
from modelviz.cli import collect_doctor_report


def main() -> int:
    doctor = collect_doctor_report()
    results: list[dict] = []

    try:
        import torch
        import torchvision
        import torchvision.models as models

        cases = [
            ("resnet18", "torchvision", models.resnet18(weights=None).eval(), (1, 3, 224, 224)),
            ("resnet50", "torchvision", models.resnet50(weights=None).eval(), (1, 3, 224, 224)),
            ("vgg16", "torchvision", models.vgg16(weights=None).eval(), (1, 3, 224, 224)),
            ("mobilenet_v2", "torchvision", models.mobilenet_v2(weights=None).eval(), (1, 3, 224, 224)),
        ]
        frameworks = {"torch": torch.__version__, "torchvision": torchvision.__version__}
        for name, source, model, shape in cases:
            x = torch.randn(*shape)
            true_params = sum(p.numel() for p in model.parameters())
            t0 = time.perf_counter()
            rep = modelviz.draw(model, input_data=x, style="atlas")
            ms = (time.perf_counter() - t0) * 1000.0
            svg = rep.svg if hasattr(rep, "svg") else str(rep)
            ET.fromstring(svg)
            results.append({
                "model": name,
                "source": source,
                "input_shape": list(shape),
                "true_params": true_params,
                "render_ms": round(ms, 1),
                "svg_bytes": len(svg.encode("utf-8")),
                "xml_valid": True,
            })
            print(f"  {name:<14s} | {true_params:>12,d} params | {ms:6.1f} ms | {len(svg):>7d} B | XML OK")
    except ImportError as exc:
        frameworks = {}
        print(f"Optional vision dependencies not installed; skipping PyTorch models: {exc}")

    report = {
        "modelviz_version": modelviz.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "rust_backend": doctor["rust_backend"],
        "frameworks": frameworks,
        "models": results,
    }
    out = ROOT / "figure_analysis" / "beta_verification_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
