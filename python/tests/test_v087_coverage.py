"""Graph fidelity & extended architecture coverage tests for ModelViz 0.8.7."""

from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import modelviz
from modelviz.adapters.pytorch import extract_pytorch_model
from modelviz.analysis import collapse_to_stage_overview

HAS_TORCHVISION = importlib.util.find_spec("torchvision") is not None
HAS_SKLEARN = (
    importlib.util.find_spec("sklearn") is not None
    and importlib.util.find_spec("numpy") is not None
)


class TestV087CoverageAndFidelity(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCHVISION, "torchvision not installed")
    def test_resnet_overview_preserves_input_output_boundaries(self) -> None:
        import torchvision.models as models

        for name, model in (
            ("ResNet-18", models.resnet18(weights=None).eval()),
            ("ResNet-50", models.resnet50(weights=None).eval()),
        ):
            ir = extract_pytorch_model(model, input_shape=(1, 3, 224, 224))
            ov = collapse_to_stage_overview(ir)
            op_types = [n.op_type for n in ov.nodes]
            self.assertEqual(op_types[0], "input", f"{name} overview lost Input boundary pill")
            self.assertEqual(op_types[-1], "output", f"{name} overview lost Output boundary pill")
            rep = modelviz.draw(ov, style="scientific")
            self.assertTrue(rep.validation is not None and rep.validation["is_valid"])

    @unittest.skipUnless(HAS_SKLEARN, "scikit-learn and numpy not installed")
    def test_extended_sklearn_ensembles_and_pipelines(self) -> None:
        import numpy as np
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import (
            ExtraTreesClassifier,
            HistGradientBoostingClassifier,
            RandomForestClassifier,
            StackingClassifier,
            VotingClassifier,
        )
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        from modelviz.adapters.sklearn import extract_sklearn_model

        rng = np.random.default_rng(7)
        X = rng.normal(size=(50, 6))
        y = rng.integers(0, 2, size=50)

        estimators = [
            ExtraTreesClassifier(n_estimators=4, max_depth=3, random_state=7).fit(X, y),
            HistGradientBoostingClassifier(max_iter=4, random_state=7).fit(X, y),
            RandomForestClassifier(n_estimators=4, max_depth=3, random_state=7).fit(X, y),
            VotingClassifier(
                estimators=[("lr", LogisticRegression()), ("et", ExtraTreesClassifier(n_estimators=3, random_state=7))]
            ).fit(X, y),
            StackingClassifier(
                estimators=[("lr", LogisticRegression()), ("rf", RandomForestClassifier(n_estimators=3, random_state=7))],
                final_estimator=LogisticRegression(),
            ).fit(X, y),
            Pipeline([
                ("prep", ColumnTransformer([("a", StandardScaler(), [0, 1, 2]), ("b", StandardScaler(), [3, 4, 5])])),
                ("clf", LogisticRegression()),
            ]).fit(X, y),
        ]
        for est in estimators:
            ir = extract_sklearn_model(est)
            rep = modelviz.draw(ir, style="scientific")
            self.assertTrue(rep.validation is not None and rep.validation["is_valid"], type(est).__name__)
            parsed = json.loads(rep.to_json())
            self.assertEqual(len(parsed["nodes"]), len(ir.nodes))
            self.assertEqual(len(parsed["edges"]), len(ir.edges))

    def test_unet_even_and_odd_resolutions(self) -> None:
        class PadUNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.enc = nn.Conv2d(1, 8, 3, padding=1)
                self.pool = nn.MaxPool2d(2)
                self.bot = nn.Conv2d(8, 16, 3, padding=1)
                self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
                self.dec = nn.Conv2d(24, 8, 3, padding=1)
                self.out = nn.Conv2d(8, 2, 1)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                e = torch.relu(self.enc(x))
                b = torch.relu(self.bot(self.pool(e)))
                u = nn.functional.interpolate(b, size=e.shape[2:], mode="bilinear", align_corners=False)
                return self.out(torch.relu(self.dec(torch.cat([u, e], dim=1))))

        m = PadUNet().eval()
        for res in ((1, 1, 32, 32), (1, 1, 35, 37)):
            x = torch.randn(*res)
            with torch.no_grad():
                y = m(x)
            self.assertEqual(tuple(y.shape), (1, 2, res[2], res[3]))


if __name__ == "__main__":
    unittest.main()
