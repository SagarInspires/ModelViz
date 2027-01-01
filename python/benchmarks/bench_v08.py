"""Reproducible performance & scalability benchmark for ModelViz 0.8."""

from __future__ import annotations

import json
import platform
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import modelviz
from modelviz import EdgeSpec, ModelIR, NodeSpec, Provenance


def _make_chain(n: int) -> ModelIR:
    return ModelIR(
        name=f"SyntheticChain_{n}",
        family="generic",
        provenance=Provenance("bench", "0.8", "synthetic"),
        nodes=[NodeSpec(id=f"n{i}", name=f"L{i}", op="Linear", op_type="linear") for i in range(n)],
        edges=[EdgeSpec(id=f"e{i}", source=f"n{i}", target=f"n{i + 1}") for i in range(n - 1)],
        inputs=["n0"],
        outputs=[f"n{n - 1}"],
    )


def _bench_draw(label: str, model: object, *, input_data: object | None = None, runs: int = 5) -> dict:
    times_ms: list[float] = []
    svg_bytes = 0
    tracemalloc.start()
    for _ in range(runs):
        t0 = time.perf_counter()
        if input_data is not None:
            rep = modelviz.visualize(model, input_data=input_data, style="scientific")
            svg_bytes = len(rep.files.get("01_architecture.svg", "").encode("utf-8"))
        else:
            rep = modelviz.draw(model, style="scientific")
            svg_bytes = len(rep.svg.encode("utf-8"))
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    times_ms.sort()
    p95_idx = min(len(times_ms) - 1, int(round(0.95 * (len(times_ms) - 1))))
    return {
        "benchmark": label,
        "runs": runs,
        "median_ms": round(statistics.median(times_ms), 2),
        "p95_ms": round(times_ms[p95_idx], 2),
        "peak_py_kb": round(peak / 1024.0, 1),
        "svg_bytes": svg_bytes,
    }


def main() -> int:
    cnn = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(32, 10),
    )
    x_cnn = torch.randn(1, 3, 64, 64)

    results = [
        _bench_draw("Synthetic DAG (100 nodes)", _make_chain(100), runs=5),
        _bench_draw("Synthetic DAG (1,000 nodes)", _make_chain(1000), runs=3),
        _bench_draw("Synthetic DAG (5,000 nodes)", _make_chain(5000), runs=3),
        _bench_draw("PyTorch CNN full visualize()", cnn, input_data=x_cnn, runs=3),
    ]

    meta = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    out_dir = ROOT / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "perf_08.json").write_text(
        json.dumps({"environment": meta, "results": results}, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# ModelViz 0.8 — Performance & Scalability Report",
        "",
        f"- **Platform:** {meta['platform']} ({meta['machine']})",
        f"- **Python:** {meta['python']} · **PyTorch:** {meta['torch']}",
        "",
        "| Benchmark | Runs | Median (ms) | p95 (ms) | Peak Python Alloc (KB) | SVG Bytes |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['benchmark']} | {r['runs']} | {r['median_ms']:.2f} | {r['p95_ms']:.2f} "
            f"| {r['peak_py_kb']:.1f} | {r['svg_bytes']:,} |"
        )
    lines.append("")
    md = "\n".join(lines)
    doc_path = ROOT / "docs" / "PERFORMANCE_REPORT_08.md"
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    doc_path.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
