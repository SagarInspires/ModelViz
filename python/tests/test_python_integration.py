"""End-to-end integration tests for the Python -> Rust ModelViz pipeline."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import modelviz
from modelviz import (
    EdgeSpec,
    ExtractionError,
    GroupSpec,
    ModelIR,
    NodeSpec,
    ParameterStats,
    Provenance,
    TensorSpec,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None


def _build_medical_unet_ir() -> ModelIR:
    return ModelIR(
        name="MedicalUNet2D",
        family="unet",
        description="2D medical image segmentation U-Net",
        provenance=Provenance("python-test", "1.0", "verified_spec"),
        groups=[
            GroupSpec(id="enc", label="Encoder", role="encoder"),
            GroupSpec(id="bot", label="Bottleneck", role="bottleneck"),
            GroupSpec(id="dec", label="Decoder", role="decoder"),
        ],
        nodes=[
            NodeSpec(
                id="input",
                name="MRI Slice",
                op="Input",
                op_type="input",
                outputs=[TensorSpec("x", (1, 1, 256, 256))],
            ),
            NodeSpec(
                id="e1",
                name="Enc 1",
                op="Conv2d k=3x3 s=1 p=1",
                op_type="conv2d",
                group="enc",
                outputs=[TensorSpec("f1", (1, 64, 256, 256))],
                params=ParameterStats(total=37_504, trainable=37_504),
                extra={"kernel": 3, "stride": 1, "padding": 1},
            ),
            NodeSpec(
                id="b1",
                name="Bottleneck",
                op="Conv2d k=3x3 s=1 p=1",
                op_type="conv2d",
                group="bot",
                outputs=[TensorSpec("b", (1, 256, 64, 64))],
                params=ParameterStats(total=590_080, trainable=590_080),
                extra={"kernel": 3, "stride": 1, "padding": 1},
            ),
            NodeSpec(
                id="d1",
                name="Dec 1",
                op="ConvT2d k=2x2 s=2",
                op_type="conv_transpose2d",
                group="dec",
                outputs=[TensorSpec("d", (1, 64, 256, 256))],
                params=ParameterStats(total=65_600, trainable=65_600),
                extra={"kernel": 2, "stride": 2},
            ),
            NodeSpec(id="output", name="Mask", op="Output", op_type="output"),
        ],
        edges=[
            EdgeSpec(id="e1", source="input", target="e1"),
            EdgeSpec(id="e2", source="e1", target="b1"),
            EdgeSpec(id="e3", source="b1", target="d1"),
            EdgeSpec(id="e4", source="e1", target="d1", kind="skip_concat", label="skip 64ch"),
            EdgeSpec(id="e5", source="d1", target="output"),
        ],
        inputs=["input"],
        outputs=["output"],
    )


def _build_small_transformer_ir() -> ModelIR:
    return ModelIR(
        name="MiniTransformer",
        family="transformer",
        description="Compact Transformer encoder block",
        provenance=Provenance("python-test", "1.0", "verified_spec"),
        nodes=[
            NodeSpec(id="in", name="Tokens", op="Input", op_type="input"),
            NodeSpec(
                id="mha",
                name="Self-Attn",
                op="MHA (4 heads × 32d)",
                op_type="mha",
                params=ParameterStats(total=66_048, trainable=66_048),
                extra={"heads": 4, "head_dim": 32},
            ),
            NodeSpec(id="add", name="Add", op="Add (⊕)", op_type="add"),
            NodeSpec(id="out", name="Hidden", op="Output", op_type="output"),
        ],
        edges=[
            EdgeSpec(id="e1", source="in", target="mha"),
            EdgeSpec(id="e2", source="mha", target="add"),
            EdgeSpec(id="e3", source="in", target="add", kind="residual_skip", label="residual"),
            EdgeSpec(id="e4", source="add", target="out"),
        ],
        inputs=["in"],
        outputs=["out"],
    )


class TestPythonRustBridge(unittest.TestCase):
    def test_draw_all_styles_and_save(self) -> None:
        ir = _build_medical_unet_ir()
        with tempfile.TemporaryDirectory() as tmp:
            for style in ("modern", "scientific", "technical"):
                report = modelviz.draw(ir, style=style)
                self.assertTrue(report.svg.startswith("<svg "))
                self.assertIn("MedicalUNet2D", report.svg)
                self.assertIsNotNone(report.validation)
                assert report.validation is not None
                self.assertTrue(report.validation["is_valid"])

                svg_path = report.save(Path(tmp) / f"unet_{style}.svg")
                self.assertTrue(svg_path.is_file())
            html_path = report.save(Path(tmp) / "unet.html")
            self.assertIn("<!DOCTYPE html>", html_path.read_text(encoding="utf-8"))

    def test_compare_two_models(self) -> None:
        a = _build_medical_unet_ir()
        b = _build_small_transformer_ir()
        cmp_report = modelviz.compare(a, b, style="modern")
        self.assertIn("MedicalUNet2D", cmp_report.svg)
        self.assertIn("MiniTransformer", cmp_report.svg)

    def test_research_report_bundle(self) -> None:
        ir = _build_medical_unet_ir()
        rr = modelviz.research_report(ir)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = rr.save(tmp)
            expected = {
                "01_architecture_modern.svg",
                "02_architecture_scientific.svg",
                "03_computational_technical.svg",
                "04_model_summary.json",
                "05_validation.json",
                "report.html",
            }
            actual = {p.name for p in out_dir.iterdir()}
            self.assertTrue(expected.issubset(actual))

    def test_rejects_unknown_model_type(self) -> None:
        with self.assertRaises(ExtractionError):
            modelviz.draw(object())

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_real_pytorch_resnet_block(self) -> None:
        import torch.nn as nn

        model = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, 10),
        )
        report = modelviz.draw(model, input_shape=(1, 3, 32, 32), style="scientific")
        self.assertIn("<svg ", report.svg)
        assert report.validation is not None
        self.assertTrue(report.validation["is_valid"])

    @unittest.skipUnless(HAS_SKLEARN, "sklearn not installed")
    def test_real_sklearn_pipeline(self) -> None:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=4, max_depth=3)),
        ])
        report = modelviz.draw(pipe, style="technical")
        self.assertIn("<svg ", report.svg)
        assert report.validation is not None
        self.assertTrue(report.validation["is_valid"])


if __name__ == "__main__":
    unittest.main()
