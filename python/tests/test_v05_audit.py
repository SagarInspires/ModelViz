"""Correctness & numerical audit tests for ModelViz 0.5."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import modelviz
from modelviz.analysis import (
    capture_activations,
    compute_input_saliency_tensor,
    compute_integrated_gradients,
)


class _ExplodingNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 4, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _ = self.conv(x)
        raise RuntimeError("boom during forward")


class _DictOutputNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(8, 3)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"logits": self.fc(x)}


class TestV05Audit(unittest.TestCase):
    def test_hook_cleanup_and_mode_restore_on_exception(self) -> None:
        model = _ExplodingNet()
        model.train(True)
        with self.assertRaises(RuntimeError):
            capture_activations(model, torch.randn(1, 1, 8, 8))
        self.assertTrue(model.training)
        self.assertEqual(len(model.conv._forward_hooks), 0)

    def test_saliency_matches_finite_difference_and_preserves_grad(self) -> None:
        torch.manual_seed(7)
        model = nn.Sequential(nn.Linear(6, 5), nn.Tanh(), nn.Linear(5, 2)).double()
        model.train(True)

        # Seed a sentinel gradient on a parameter
        p0 = next(model.parameters())
        p0.grad = torch.full_like(p0, 12.345)
        sentinel = p0.grad.clone()

        x = torch.randn(1, 6, dtype=torch.float64)
        grad, _desc = compute_input_saliency_tensor(model, x, target_index=1)

        # Parameter .grad and training mode must remain untouched
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(p0.grad, sentinel))

        # Central finite-difference check
        eps = 1e-6
        fd = torch.zeros_like(x)
        for i in range(x.shape[1]):
            xp = x.clone()
            xm = x.clone()
            xp[0, i] += eps
            xm[0, i] -= eps
            fd[0, i] = (model(xp)[0, 1] - model(xm)[0, 1]) / (2.0 * eps)

        max_err = float((grad - fd).abs().max().item())
        self.assertLess(max_err, 1e-6)

    def test_integrated_gradients_completeness_axiom(self) -> None:
        torch.manual_seed(11)
        model = nn.Sequential(nn.Linear(5, 8), nn.GELU(), nn.Linear(8, 2))
        x = torch.randn(1, 5)
        _ig, completeness_err, _desc = compute_integrated_gradients(
            model, x, steps=48, target_index=0
        )
        self.assertLess(completeness_err, 1e-2)

    def test_dict_output_supported(self) -> None:
        model = _DictOutputNet()
        x = torch.randn(1, 8)
        acts = capture_activations(model, x)
        self.assertGreaterEqual(len(acts), 1)
        grad, desc = compute_input_saliency_tensor(model, x, target_index=0)
        self.assertEqual(tuple(grad.shape), (1, 8))
        self.assertEqual(desc, "class logit[0]")

    def test_publication_plate_generated(self) -> None:
        model = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(8, 3),
        )
        x = torch.randn(1, 1, 16, 16)
        report = modelviz.visualize(
            model,
            input_data=x,
            outputs=("architecture", "activations", "tensor_flow", "parameters", "saliency", "integrated_gradients"),
            style="scientific",
        )
        self.assertIn("00_publication_plate.svg", report.files)
        self.assertIn("07_integrated_gradients.svg", report.files)
        plate = report.files["00_publication_plate.svg"]
        self.assertTrue(plate.startswith("<svg "))
        self.assertIn("ModelViz Publication Plate", plate)
        self.assertIn("A</text>", plate)
        self.assertIn("B</text>", plate)


if __name__ == "__main__":
    unittest.main()
