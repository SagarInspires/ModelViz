"""Real-world validation & benchmark harness for ModelViz 0.8.6."""

from __future__ import annotations

import json
import platform
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torchvision
import torchvision.models as models
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import modelviz
from modelviz.adapters.pytorch import extract_pytorch_model
from modelviz.adapters.sklearn import extract_sklearn_model
from modelviz.analysis import collapse_to_stage_overview, render_parameter_analysis_svg


@dataclass
class RealModelResult:
    name: str
    library: str
    status: str
    input_shape: str
    output_shape: str
    native_params: int | None
    extracted_params: int | None
    params_match: bool | None
    raw_nodes: int
    raw_edges: int
    overview_nodes: int
    overview_edges: int
    extract_ms: float
    collapse_ms: float
    render_ms: float
    overview_svg_bytes: int
    flops_total: int
    notes: str = ""


def _eval_torchvision(name: str, model: torch.nn.Module, shape: tuple[int, ...], out_dir: Path) -> RealModelResult:
    torch.manual_seed(42)
    model.eval()
    x = torch.randn(*shape)
    with torch.no_grad():
        y = model(x)
    out_shape = str(tuple(int(d) for d in y.shape))
    native_params = sum(int(p.numel()) for p in model.parameters())

    t0 = time.perf_counter()
    ir = extract_pytorch_model(model, input_shape=shape)
    extract_ms = (time.perf_counter() - t0) * 1000.0

    extracted_params = sum(n.params.total for n in ir.nodes if not n.params.shared)
    flops_total = sum(
        int(n.extra["execution"]["flops"])
        for n in ir.nodes
        if isinstance(n.extra.get("execution"), dict) and n.extra["execution"].get("flops") is not None
    )

    t1 = time.perf_counter()
    ov = collapse_to_stage_overview(ir)
    collapse_ms = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    rep = modelviz.draw(ov, style="scientific")
    render_ms = (time.perf_counter() - t2) * 1000.0

    ET.fromstring(rep.svg)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep.save(out_dir / f"{name.lower()}_overview.svg")
    (out_dir / f"{name.lower()}_parameters.svg").write_text(
        render_parameter_analysis_svg(ir, style="scientific"),
        encoding="utf-8",
    )

    match = extracted_params == native_params
    valid = bool(rep.validation and rep.validation.get("is_valid"))
    status = "VERIFIED" if (match and valid) else "FAILED"
    notes = "" if match else f"param mismatch ({extracted_params:,} vs {native_params:,})"
    return RealModelResult(
        name=name,
        library=f"torchvision {torchvision.__version__}",
        status=status,
        input_shape=str(shape),
        output_shape=out_shape,
        native_params=native_params,
        extracted_params=extracted_params,
        params_match=match,
        raw_nodes=len(ir.nodes),
        raw_edges=len(ir.edges),
        overview_nodes=len(ov.nodes),
        overview_edges=len(ov.edges),
        extract_ms=round(extract_ms, 1),
        collapse_ms=round(collapse_ms, 2),
        render_ms=round(render_ms, 1),
        overview_svg_bytes=len(rep.svg.encode("utf-8")),
        flops_total=flops_total,
        notes=notes,
    )


def _eval_sklearn(name: str, est: object, out_dir: Path) -> RealModelResult:
    t0 = time.perf_counter()
    ir = extract_sklearn_model(est)
    extract_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    ov = collapse_to_stage_overview(ir)
    collapse_ms = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    rep = modelviz.draw(ov, style="scientific")
    render_ms = (time.perf_counter() - t2) * 1000.0

    ET.fromstring(rep.svg)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep.save(out_dir / f"sklearn_{name.lower()}.svg")
    valid = bool(rep.validation and rep.validation.get("is_valid"))
    return RealModelResult(
        name=name,
        library="scikit-learn",
        status="VERIFIED" if valid else "FAILED",
        input_shape="(N, 6)",
        output_shape="(N,)",
        native_params=None,
        extracted_params=None,
        params_match=None,
        raw_nodes=len(ir.nodes),
        raw_edges=len(ir.edges),
        overview_nodes=len(ov.nodes),
        overview_edges=len(ov.edges),
        extract_ms=round(extract_ms, 2),
        collapse_ms=round(collapse_ms, 2),
        render_ms=round(render_ms, 1),
        overview_svg_bytes=len(rep.svg.encode("utf-8")),
        flops_total=0,
    )


def main() -> int:
    out_dir = ROOT / "examples" / "gallery_v086"
    results: list[RealModelResult] = [
        _eval_torchvision("ResNet-18", models.resnet18(weights=None), (1, 3, 224, 224), out_dir),
        _eval_torchvision("ResNet-50", models.resnet50(weights=None), (1, 3, 224, 224), out_dir),
        _eval_torchvision("VGG-16", models.vgg16(weights=None), (1, 3, 224, 224), out_dir),
        _eval_torchvision("MobileNetV2", models.mobilenet_v2(weights=None), (1, 3, 224, 224), out_dir),
    ]

    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 6))
    y = rng.integers(0, 2, size=40)
    results.extend([
        _eval_sklearn("RandomForest", RandomForestClassifier(n_estimators=4, max_depth=3, random_state=42).fit(X, y), out_dir),
        _eval_sklearn("GradientBoosting", GradientBoostingClassifier(n_estimators=4, max_depth=2, random_state=42).fit(X, y), out_dir),
        _eval_sklearn("LogisticRegression", LogisticRegression().fit(X, y), out_dir),
        _eval_sklearn("SVC", SVC().fit(X, y), out_dir),
    ])

    bench_dir = ROOT / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
    }
    (bench_dir / "validation_v086.json").write_text(
        json.dumps({"environment": meta, "results": [asdict(r) for r in results]}, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# ModelViz 0.8.6 — Independent Real-Model Validation Evidence",
        "",
        f"- **Platform:** {meta['platform']}",
        f"- **Python:** {meta['python']} · **PyTorch:** {meta['torch']} · **torchvision:** {meta['torchvision']}",
        "",
        "| Model | Library | Status | Input → Output | Native / Extracted Params | Raw (N/E) | Overview (N/E) | Extract ms | Render ms | SVG Bytes | Est. FLOPs (2×MACs) |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        p_txt = (
            f"{r.native_params:,} / {r.extracted_params:,}"
            if r.native_params is not None
            else "—"
        )
        fl_txt = f"{r.flops_total:,}" if r.flops_total > 0 else "—"
        lines.append(
            f"| **{r.name}** | {r.library} | **{r.status}** | `{r.input_shape}` → `{r.output_shape}` "
            f"| {p_txt} | {r.raw_nodes}/{r.raw_edges} | {r.overview_nodes}/{r.overview_edges} "
            f"| {r.extract_ms:.1f} | {r.render_ms:.1f} | {r.overview_svg_bytes:,} | {fl_txt} |"
        )
    lines.extend([
        "",
        "## Optional Libraries Not Installed Locally",
        "- `transformers` (Hugging Face BERT / ViT): skipped in this local environment.",
        "- `torch_geometric` (PyG GCN / GAT): skipped in this local environment.",
        "",
    ])
    md = "\n".join(lines)
    (ROOT / "docs" / "VALIDATION_EVIDENCE_086.md").write_text(md, encoding="utf-8")
    print(md)
    failed = sum(1 for r in results if r.status != "VERIFIED")
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
