"""Real ResNet-18 integration smoke test matching Google Colab / Linux workflow."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

HAS_TORCHVISION = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("torchvision") is not None
)


@unittest.skipUnless(HAS_TORCHVISION, "torch and torchvision required")
class TestColabResNet18Smoke(unittest.TestCase):
    def test_resnet18_full_visualize(self) -> None:
        import torch
        import torchvision.models as models
        import modelviz

        torch.manual_seed(42)
        model = models.resnet18(weights=None)
        model.eval()

        x = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            y = model(x)
        self.assertEqual(tuple(y.shape), (1, 1000))

        report = modelviz.visualize(model, input_data=x, style="scientific")
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = report.save(Path(tmp) / "resnet18_output")
            arch_svg = out_dir / "01_architecture.svg"
            self.assertTrue(arch_svg.is_file())
            content = arch_svg.read_text(encoding="utf-8")
            self.assertTrue(content.startswith("<svg "))
            self.assertGreater(len(content), 1000)


if __name__ == "__main__":
    unittest.main()
