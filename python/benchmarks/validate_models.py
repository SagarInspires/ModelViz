"""Reproducible real-world model extraction & validation suite for ModelViz 0.3."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import modelviz


@dataclass
class ValidationRecord:
    model_name: str
    framework: str
    status: str  # "PASS", "PARTIAL", "FAIL"
    extraction_mode: str
    nodes: int
    edges: int
    groups: int
    extracted_params: int
    expected_params: int | None
    param_match: bool | None
    verified_pct: float
    inferred_pct: float
    runtime_dep_pct: float
    unresolved_pct: float
    rust_valid: bool
    extract_ms: float
    render_ms: float
    svg_bytes: int
    notes: str = ""


def _coverage_breakdown(ir_dict: dict[str, Any]) -> tuple[float, float, float, float]:
    nodes = ir_dict.get("nodes", [])
    total = len(nodes)
    if total == 0:
        return (100.0, 0.0, 0.0, 0.0)
    counts: dict[str, int] = {}
    for n in nodes:
        cov = str(n.get("coverage", "inferred"))
        counts[cov] = counts.get(cov, 0) + 1
    pct = lambda k: round(100.0 * counts.get(k, 0) / total, 1)
    return (pct("verified"), pct("inferred"), pct("runtime_dependent"), pct("unresolved"))


def _sum_ir_params(ir_dict: dict[str, Any]) -> int:
    total = 0
    for n in ir_dict.get("nodes", []):
        p = n.get("params", {})
        if not p.get("shared", False):
            total += int(p.get("total", 0))
    return total


def _eval_model(
    label: str,
    framework: str,
    model: Any,
    *,
    input_shape: tuple[int, ...] | None = None,
    expected_params: int | None = None,
    save_svg_dir: Path | None = None,
    slug: str = "",
) -> ValidationRecord:
    try:
        t0 = time.perf_counter()
        from modelviz.adapters import extract_model

        ir = extract_model(model, input_shape=input_shape)
        t_extract = (time.perf_counter() - t0) * 1000.0

        ir_dict = ir.to_dict()
        t1 = time.perf_counter()
        report = modelviz.draw(ir, style="modern")
        t_render = (time.perf_counter() - t1) * 1000.0

        val = report.validation or {}
        rust_valid = bool(val.get("is_valid", False))
        ext_params = _sum_ir_params(ir_dict)
        param_match = None if expected_params is None else (ext_params == expected_params)
        ver, inf, rdep, unres = _coverage_breakdown(ir_dict)

        svg_ok = report.svg.startswith("<svg ") and report.svg.rstrip().endswith("</svg>")
        if save_svg_dir is not None and slug:
            save_svg_dir.mkdir(parents=True, exist_ok=True)
            report.save(save_svg_dir / f"{slug}.svg")
            report.save(save_svg_dir / f"{slug}.html")

        mode = ir.provenance.extraction_mode
        if not rust_valid or not svg_ok:
            status = "FAIL"
        elif param_match is False or rdep > 0.0 or unres > 0.0:
            status = "PARTIAL"
        else:
            status = "PASS"

        notes = ""
        if param_match is False:
            notes = f"param mismatch (got {ext_params}, expected {expected_params})"
        elif rdep > 0.0:
            notes = f"fallback mode ({mode})"

        return ValidationRecord(
            model_name=label,
            framework=framework,
            status=status,
            extraction_mode=mode,
            nodes=len(ir.nodes),
            edges=len(ir.edges),
            groups=len(ir.groups),
            extracted_params=ext_params,
            expected_params=expected_params,
            param_match=param_match,
            verified_pct=ver,
            inferred_pct=inf,
            runtime_dep_pct=rdep,
            unresolved_pct=unres,
            rust_valid=rust_valid,
            extract_ms=round(t_extract, 1),
            render_ms=round(t_render, 1),
            svg_bytes=len(report.svg.encode("utf-8")),
            notes=notes,
        )
    except Exception as exc:
        return ValidationRecord(
            model_name=label,
            framework=framework,
            status="FAIL",
            extraction_mode="error",
            nodes=0,
            edges=0,
            groups=0,
            extracted_params=0,
            expected_params=expected_params,
            param_match=False if expected_params is not None else None,
            verified_pct=0.0,
            inferred_pct=0.0,
            runtime_dep_pct=0.0,
            unresolved_pct=0.0,
            rust_valid=False,
            extract_ms=0.0,
            render_ms=0.0,
            svg_bytes=0,
            notes=f"{type(exc).__name__}: {exc}",
        )


def _pytorch_models() -> list[tuple[str, str, Any, tuple[int, ...] | None]]:
    import torch
    import torch.nn as nn

    class MiniResBlock(nn.Module):
        def __init__(self, ch: int = 32) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(ch)
            self.relu = nn.ReLU()
            self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(ch)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            identity = x
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            return self.relu(out + identity)

    class MiniResNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Conv2d(3, 32, 3, stride=2, padding=1)
            self.bn = nn.BatchNorm2d(32)
            self.relu = nn.ReLU()
            self.block1 = MiniResBlock(32)
            self.block2 = MiniResBlock(32)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.flatten = nn.Flatten()
            self.fc = nn.Linear(32, 10)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.relu(self.bn(self.stem(x)))
            x = self.block1(x)
            x = self.block2(x)
            x = self.flatten(self.pool(x))
            return self.fc(x)

    class MiniMobileNetBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pw1 = nn.Conv2d(16, 48, 1, bias=False)
            self.dw = nn.Conv2d(48, 48, 3, padding=1, groups=48, bias=False)
            self.act = nn.SiLU()
            self.pw2 = nn.Conv2d(48, 16, 1, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.pw2(self.act(self.dw(self.act(self.pw1(x)))))

    class MiniTransformerEncoder(nn.Module):
        def __init__(self, d_model: int = 64, nhead: int = 4) -> None:
            super().__init__()
            self.ln1 = nn.LayerNorm(d_model)
            self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
            self.ln2 = nn.LayerNorm(d_model)
            self.fc1 = nn.Linear(d_model, d_model * 4)
            self.gelu = nn.GELU()
            self.fc2 = nn.Linear(d_model * 4, d_model)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.ln1(x)
            attn_out, _ = self.attn(h, h, h)
            x = x + attn_out
            h2 = self.ln2(x)
            return x + self.fc2(self.gelu(self.fc1(h2)))

    class MiniUNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc1 = nn.Conv2d(1, 16, 3, padding=1)
            self.pool = nn.MaxPool2d(2)
            self.bot = nn.Conv2d(16, 32, 3, padding=1)
            self.up = nn.ConvTranspose2d(32, 16, 2, stride=2)
            self.dec1 = nn.Conv2d(32, 16, 3, padding=1)
            self.head = nn.Conv2d(16, 2, 1)
            self.relu = nn.ReLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            e1 = self.relu(self.enc1(x))
            b = self.relu(self.bot(self.pool(e1)))
            u = self.up(b)
            d1 = self.relu(self.dec1(torch.cat([u, e1], dim=1)))
            return self.head(d1)

    class SharedWeightMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.shared_fc = nn.Linear(32, 32)
            self.relu = nn.ReLU()
            self.out = nn.Linear(32, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.relu(self.shared_fc(x))
            x = self.relu(self.shared_fc(x))
            return self.out(x)

    class DynamicBranchNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(16, 16)
            self.fc_pos = nn.Linear(16, 4)
            self.fc_neg = nn.Linear(16, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.fc1(x)
            if h.mean() > 0:
                return self.fc_pos(h)
            return self.fc_neg(h)

    return [
        ("MiniResNet", "pytorch_resnet", MiniResNet(), (1, 3, 64, 64)),
        ("MiniMobileNetBlock", "pytorch_mobilenet", MiniMobileNetBlock(), (1, 16, 32, 32)),
        ("MiniTransformerEncoder", "pytorch_transformer", MiniTransformerEncoder(), (1, 16, 64)),
        ("MiniUNet", "pytorch_unet", MiniUNet(), (1, 1, 64, 64)),
        ("LSTMModel", "pytorch_lstm", nn.LSTM(input_size=16, hidden_size=32, num_layers=2, batch_first=True), (2, 10, 16)),
        ("GRUModel", "pytorch_gru", nn.GRU(input_size=16, hidden_size=32, num_layers=1, batch_first=True), (2, 10, 16)),
        ("SharedWeightMLP", "pytorch_shared_weights", SharedWeightMLP(), (1, 32)),
        ("DynamicBranchNet", "pytorch_dynamic_cf", DynamicBranchNet(), (1, 16)),
    ]


def _sklearn_models() -> list[tuple[str, str, Any]]:
    import numpy as np
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import (
        GradientBoostingClassifier,
        RandomForestClassifier,
        StackingClassifier,
        VotingClassifier,
    )
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    rng = np.random.default_rng(42)
    X = rng.normal(size=(60, 6))
    y = rng.integers(0, 2, size=60)

    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression())]).fit(X, y)
    ct = ColumnTransformer([("num_a", StandardScaler(), [0, 1, 2]), ("num_b", StandardScaler(), [3, 4, 5])]).fit(X, y)
    rf = RandomForestClassifier(n_estimators=6, max_depth=3, random_state=42).fit(X, y)
    gb = GradientBoostingClassifier(n_estimators=4, max_depth=2, random_state=42).fit(X, y)
    vote = VotingClassifier(
        estimators=[("lr", LogisticRegression()), ("svc", SVC(probability=True))],
        voting="soft",
    ).fit(X, y)
    stack = StackingClassifier(
        estimators=[("lr", LogisticRegression()), ("rf", RandomForestClassifier(n_estimators=4, random_state=42))],
        final_estimator=LogisticRegression(),
    ).fit(X, y)

    return [
        ("Scaler+LogReg Pipeline", "sklearn_pipeline", pipe),
        ("ColumnTransformer", "sklearn_column_transformer", ct),
        ("RandomForestClassifier", "sklearn_random_forest", rf),
        ("GradientBoostingClassifier", "sklearn_gb", gb),
        ("VotingClassifier", "sklearn_voting", vote),
        ("StackingClassifier", "sklearn_stacking", stack),
    ]


def _onnx_models(tmp_dir: Path) -> list[tuple[str, str, Path, int]]:
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    # Simple Gemm + Relu model with explicit initializer counts
    w = numpy_helper.from_array(np.zeros((16, 8), dtype=np.float32), name="W")
    b = numpy_helper.from_array(np.zeros((8,), dtype=np.float32), name="b")
    inp = helper.make_tensor_value_info("X", TensorProto.FLOAT, ["batch", 16])
    out = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["batch", 8])
    n1 = helper.make_node("Gemm", ["X", "W", "b"], ["Z"], name="gemm_0")
    n2 = helper.make_node("Relu", ["Z"], ["Y"], name="relu_0")
    graph = helper.make_graph([n1, n2], "OnnxGemmRelu", [inp], [out], initializer=[w, b])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    p1 = tmp_dir / "gemm_relu.onnx"
    onnx.save(model, str(p1))

    # Multi-input Add + Mul model
    x1 = helper.make_tensor_value_info("A", TensorProto.FLOAT, [1, 4, 8])
    x2 = helper.make_tensor_value_info("B", TensorProto.FLOAT, [1, 4, 8])
    y_out = helper.make_tensor_value_info("Out", TensorProto.FLOAT, [1, 4, 8])
    add_n = helper.make_node("Add", ["A", "B"], ["S"], name="add_0")
    relu_n = helper.make_node("Relu", ["S"], ["Out"], name="relu_1")
    g2 = helper.make_graph([add_n, relu_n], "OnnxMultiInput", [x1, x2], [y_out])
    m2 = helper.make_model(g2, opset_imports=[helper.make_opsetid("", 17)])
    p2 = tmp_dir / "multi_input.onnx"
    onnx.save(m2, str(p2))

    return [
        ("OnnxGemmRelu (dynamic batch)", "onnx_gemm_relu", p1, 16 * 8 + 8),
        ("OnnxMultiInput", "onnx_multi_input", p2, 0),
    ]


def write_markdown_report(records: list[ValidationRecord], path: Path) -> None:
    lines = [
        "# ModelViz 0.3 — Real-World Model Validation Report",
        "",
        "| Model | Framework | Status | Mode | Nodes | Edges | Params (got/exp) | Verified % | Inferred % | RuntimeDep % | Rust Valid | Extract ms | Render ms | SVG Bytes | Notes |",
        "|---|---|---|---|---:|---:|---|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    for r in records:
        p_txt = (
            f"{r.extracted_params:,}/{r.expected_params:,}"
            if r.expected_params is not None
            else f"{r.extracted_params:,}/—"
        )
        lines.append(
            f"| {r.model_name} | {r.framework} | **{r.status}** | `{r.extraction_mode}` "
            f"| {r.nodes} | {r.edges} | {p_txt} | {r.verified_pct:.1f}% | {r.inferred_pct:.1f}% "
            f"| {r.runtime_dep_pct:.1f}% | {'yes' if r.rust_valid else 'no'} "
            f"| {r.extract_ms:.1f} | {r.render_ms:.1f} | {r.svg_bytes:,} | {r.notes} |"
        )
    passed = sum(1 for r in records if r.status == "PASS")
    partial = sum(1 for r in records if r.status == "PARTIAL")
    failed = sum(1 for r in records if r.status == "FAIL")
    lines.extend([
        "",
        f"**Summary:** {passed} PASS · {partial} PARTIAL · {failed} FAIL (Total: {len(records)})",
        "",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    svg_dir = ROOT / "examples" / "real_models"
    records: list[ValidationRecord] = []

    import torch

    for name, slug, mod, shape in _pytorch_models():
        exp = sum(int(p.numel()) for p in mod.parameters())
        records.append(
            _eval_model(
                name,
                f"pytorch {torch.__version__}",
                mod,
                input_shape=shape,
                expected_params=exp,
                save_svg_dir=svg_dir,
                slug=slug,
            )
        )

    import sklearn

    for name, slug, est in _sklearn_models():
        records.append(
            _eval_model(
                name,
                f"sklearn {sklearn.__version__}",
                est,
                save_svg_dir=svg_dir,
                slug=slug,
            )
        )

    import onnx

    with tempfile.TemporaryDirectory() as tmp:
        for name, slug, path, exp_params in _onnx_models(Path(tmp)):
            records.append(
                _eval_model(
                    name,
                    f"onnx {onnx.__version__}",
                    path,
                    expected_params=exp_params,
                    save_svg_dir=svg_dir,
                    slug=slug,
                )
            )

    bench_dir = ROOT / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    (bench_dir / "validation_report.json").write_text(
        json.dumps([asdict(r) for r in records], indent=2),
        encoding="utf-8",
    )
    write_markdown_report(records, bench_dir / "validation_report.md")

    print((bench_dir / "validation_report.md").read_text(encoding="utf-8"))
    failed = sum(1 for r in records if r.status == "FAIL")
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
