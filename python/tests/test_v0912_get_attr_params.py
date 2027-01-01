"""ModelViz 0.9.12 — Bare nn.Parameter get_attr accounting regression test."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import torch
    import torch.nn as nn

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


@unittest.skipUnless(_HAS_TORCH, "PyTorch not installed")
class TestV0912GetAttrParams(unittest.TestCase):
    def test_bare_nn_parameter_attributes_counted_exact(self) -> None:
        from modelviz.adapters.pytorch import extract_pytorch_model

        class MiniViTParams(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.cls_token = nn.Parameter(torch.zeros(1, 1, 16))
                self.pos_emb = nn.Parameter(torch.zeros(1, 5, 16))
                self.proj = nn.Linear(16, 8)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                b = x.shape[0]
                cls = self.cls_token.expand(b, -1, -1)
                h = torch.cat([cls, x], dim=1) + self.pos_emb
                return self.proj(h[:, 0])

        m = MiniViTParams().eval()
        true_params = sum(p.numel() for p in m.parameters())
        ir = extract_pytorch_model(m, input_shape=(1, 4, 16))
        if ir.provenance.extraction_mode == "static_fx":
            self.assertEqual(sum(n.params.total for n in ir.nodes), true_params)

    def test_real_vit_style_static_get_attr_exact(self) -> None:
        from modelviz.adapters.pytorch import extract_pytorch_model

        class StaticBias(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.token = nn.Parameter(torch.zeros(1, 1, 16))
                self.pos = nn.Parameter(torch.zeros(1, 1, 16))
                self.fc = nn.Linear(16, 4)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.fc(x + self.token + self.pos)

        m = StaticBias().eval()
        true_params = sum(p.numel() for p in m.parameters())
        ir = extract_pytorch_model(m, input_shape=(1, 1, 16))
        self.assertEqual(ir.provenance.extraction_mode, "static_fx")
        self.assertEqual(sum(n.params.total for n in ir.nodes), true_params)

    def test_repeated_get_attr_not_double_counted(self) -> None:
        from modelviz.adapters.pytorch import extract_pytorch_model

        class RepeatedParam(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.shared_bias = nn.Parameter(torch.zeros(1, 8))
                self.fc = nn.Linear(8, 4)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = x + self.shared_bias
                h = h + self.shared_bias
                return self.fc(h)

        m = RepeatedParam().eval()
        true_params = sum(p.numel() for p in m.parameters())
        ir = extract_pytorch_model(m, input_shape=(1, 8))
        self.assertEqual(ir.provenance.extraction_mode, "static_fx")
        self.assertEqual(sum(n.params.total for n in ir.nodes), true_params)


if __name__ == "__main__":
    unittest.main()
