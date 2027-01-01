"""End-to-end Linux distribution & Google Colab verification test (ModelViz 0.8.2)."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(platform.system() == "Linux", "Linux-only distribution test")
class TestLinuxDistribution(unittest.TestCase):
    def test_installed_linux_binary_and_resnet18(self) -> None:
        import modelviz

        pkg_dir = Path(modelviz.__file__).resolve().parent
        bin_path = pkg_dir / "_bin" / "linux-x86_64" / "modelviz"
        self.assertTrue(bin_path.is_file(), f"Missing Linux binary at {bin_path}")

        with bin_path.open("rb") as fh:
            magic = fh.read(4)
        self.assertEqual(magic, b"\x7fELF", f"Expected ELF binary, got {magic!r}")
        self.assertTrue(os.access(bin_path, os.X_OK), f"Binary lacks +x permission: {bin_path}")

        # Health check on binary directly
        hc = subprocess.run([str(bin_path), "--help"], capture_output=True, text=True, check=False)
        self.assertIn("ModelViz", hc.stderr + hc.stdout)

        # Doctor check via python -m modelviz
        doc = subprocess.run(
            [sys.executable, "-m", "modelviz", "doctor", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(doc.returncode, 0, doc.stderr)
        doc_json = json.loads(doc.stdout)
        self.assertTrue(doc_json["rust_backend"]["available"])
        self.assertTrue(doc_json["rust_backend"]["compatible"])

        # Real PyTorch ResNet-18 visualization without MODELVIZ_BIN
        import torch
        import torchvision.models as models

        torch.manual_seed(42)
        model = models.resnet18(weights=None)
        model.eval()
        x = torch.randn(1, 3, 224, 224)

        report = modelviz.visualize(model, input_data=x, style="scientific")
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = report.save(Path(tmp) / "resnet18_output")
            svg_path = out_dir / "01_architecture.svg"
            self.assertTrue(svg_path.is_file())
            svg = svg_path.read_text(encoding="utf-8")
            self.assertTrue(svg.startswith("<svg "))
            self.assertGreater(len(svg), 1000)


if __name__ == "__main__":
    unittest.main()
