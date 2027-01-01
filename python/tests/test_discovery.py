"""Tests for modelviz.inspect(), input validation, and manifest.json output."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import modelviz
from modelviz.exceptions import ExtractionError


class TestDiscoveryAndManifest(unittest.TestCase):
    def test_inspect_pytorch_cnn(self) -> None:
        m = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.Linear(8, 2))
        info = modelviz.inspect(m)
        self.assertEqual(info.framework, "pytorch")
        self.assertTrue(info.has_conv2d)
        self.assertFalse(info.has_attention)
        self.assertIn("activations", info.supported_visualizations)
        self.assertIn("ModelViz Inspection", info.summary())

    def test_inspect_transformer_detects_attention(self) -> None:
        class TinyAttn(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attn = nn.MultiheadAttention(16, 2, batch_first=True)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out, _ = self.attn(x, x, x)
                return out

        info = modelviz.inspect(TinyAttn())
        self.assertTrue(info.has_attention)
        self.assertIn("attention", info.supported_visualizations)

    def test_invalid_input_type_raises_clearly(self) -> None:
        m = nn.Linear(4, 2)
        with self.assertRaises(ExtractionError):
            modelviz.visualize(m, input_data="not-a-tensor")

    def test_visualize_emits_manifest_json(self) -> None:
        m = nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.ReLU())
        report = modelviz.visualize(
            m,
            input_data=torch.randn(1, 1, 16, 16),
            outputs=("architecture", "activations", "attention", "saliency"),
        )
        self.assertIn("manifest.json", report.files)
        manifest = json.loads(report.files["manifest.json"])
        self.assertEqual(manifest["framework"], "pytorch")
        self.assertIn("attention", manifest["skipped"])
        self.assertIn("02_activations.svg", manifest["generated_files"])


if __name__ == "__main__":
    unittest.main()
