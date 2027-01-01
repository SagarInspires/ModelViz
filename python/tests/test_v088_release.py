"""Release-readiness & PNG export tests for ModelViz 0.8.8."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import modelviz

HAS_PIL = importlib.util.find_spec("PIL") is not None


class TestV088ReleaseReadiness(unittest.TestCase):
    def test_draw_accepts_input_data_quickstart(self) -> None:
        model = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))
        result = modelviz.draw(model, input_data=torch.randn(1, 128), style="scientific")
        self.assertTrue(result.svg.startswith("<svg "))
        self.assertTrue(result.validation is not None and result.validation["is_valid"])

    @unittest.skipUnless(HAS_PIL, "Pillow not installed")
    def test_save_png_produces_valid_png_file(self) -> None:
        model = nn.Sequential(nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 2))
        result = modelviz.draw(model, input_data=torch.randn(1, 16), style="modern")
        with tempfile.TemporaryDirectory() as tmp:
            png_path = result.save(Path(tmp) / "model.png", scale=1.5)
            self.assertTrue(png_path.is_file())
            raw = png_path.read_bytes()
            # Valid PNG magic bytes
            self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
            self.assertGreater(len(raw), 5_000)

    def test_png_export_works_on_svg_plate(self) -> None:
        if not HAS_PIL:
            self.skipTest("Pillow not installed")
        from modelviz.analysis.png_export import svg_to_png_bytes

        model = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU())
        rep = modelviz.visualize(model, input_data=torch.randn(1, 1, 16, 16), style="scientific")
        png = svg_to_png_bytes(rep.files["01_architecture.svg"], scale=1.5)
        self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
