"""Live numerical & rendering tests for ModelViz 0.4 deep visualization engine."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import modelviz
from modelviz.analysis import (
    capture_activations,
    capture_attention,
    compute_gradcam_or_saliency,
)


class _MiniUNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enc1 = nn.Conv2d(1, 16, 3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.bot = nn.Conv2d(16, 32, 3, padding=1)
        self.up = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = nn.Conv2d(32, 16, 3, padding=1)
        self.head = nn.Conv2d(16, 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.relu(self.enc1(x))
        b = self.relu(self.bot(self.pool(e1)))
        u = self.up(b)
        d1 = self.relu(self.dec1(torch.cat([u, e1], dim=1)))
        return self.head(d1)


class _MiniTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(32)
        self.attn = nn.MultiheadAttention(32, num_heads=4, batch_first=True)
        self.fc1 = nn.Linear(32, 64)
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(64, 32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h)
        x = x + attn_out
        return x + self.fc2(self.gelu(self.fc1(x)))


class TestDeepVisualization(unittest.TestCase):
    def test_unet_activations_saliency_and_visualize_bundle(self) -> None:
        torch.manual_seed(0)
        model = _MiniUNet()
        x = torch.randn(1, 1, 32, 32)

        acts = capture_activations(model, x, max_layers=6, max_channels=4)
        self.assertGreaterEqual(len(acts), 4)
        self.assertEqual(acts[0].shape, (1, 16, 32, 32))
        self.assertEqual(len(acts[0].feature_maps), 4)

        sal = compute_gradcam_or_saliency(model, x)
        self.assertIsNotNone(sal)
        assert sal is not None
        self.assertEqual(len(sal.heatmap), 24)
        self.assertEqual(len(sal.heatmap[0]), 24)

        report = modelviz.visualize(
            model,
            input_data=x,
            outputs=("architecture", "activations", "tensor_flow", "parameters", "saliency"),
            style="modern",
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = report.save(tmp)
            names = {p.name for p in out_dir.iterdir()}
            for expected in (
                "01_architecture.svg",
                "02_activations.svg",
                "04_tensor_flow.svg",
                "05_parameters.svg",
                "06_saliency.svg",
                "report.html",
            ):
                self.assertIn(expected, names)
            self.assertIn("<svg ", (out_dir / "02_activations.svg").read_text(encoding="utf-8"))

    def test_transformer_real_attention_weights_and_entropy(self) -> None:
        torch.manual_seed(1)
        model = _MiniTransformer()
        x = torch.randn(1, 10, 32)

        attns = capture_attention(model, x, max_heads=4, max_seq=10)
        self.assertEqual(len(attns), 1)
        rec = attns[0]
        self.assertEqual(rec.num_heads, 4)
        self.assertEqual(rec.seq_len, 10)
        # Every query row of real softmax attention sums to ~1.0
        for row in rec.matrices[0]:
            self.assertAlmostEqual(sum(row), 1.0, places=4)
        for ent in rec.head_entropies:
            self.assertGreaterEqual(ent, 0.0)

        report = modelviz.visualize(
            model,
            input_data=x,
            outputs=("architecture", "attention", "tensor_flow", "parameters"),
            style="scientific",
        )
        self.assertIn("03_attention.svg", report.files)
        self.assertIn("Multi-Head Attention Heatmaps", report.files["03_attention.svg"])


if __name__ == "__main__":
    unittest.main()
