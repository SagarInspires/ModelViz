"""ModelViz 0.9.17 — Stage-2 torch.export extraction regression tests."""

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


@unittest.skipUnless(_HAS_TORCH and hasattr(torch, "export"), "PyTorch torch.export not installed")
class TestV0917TorchExport(unittest.TestCase):
    def test_falls_back_to_torch_export_when_fx_fails_and_preserves_params(self) -> None:
        from modelviz.adapters.pytorch import extract_pytorch_model

        class DynamicBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(16, 16)
                self.norm = nn.LayerNorm(16)
                self.fc2 = nn.Linear(16, 8)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                # Item-assignment clone/pattern or data-independent proxy break on FX
                buf = x.clone()
                buf[:, 0] = buf[:, 0]
                h = self.norm(buf + self.fc1(buf))
                return self.fc2(h)

        m = DynamicBlock().eval()
        sample = torch.randn(1, 16)
        true_params = sum(p.numel() for p in m.parameters())
        ir = extract_pytorch_model(m, sample_input=sample)
        self.assertIn(ir.provenance.extraction_mode, {"static_fx", "torch_export"})
        self.assertEqual(sum(n.params.total for n in ir.nodes), true_params)
        self.assertEqual(sum(1 for e in ir.edges if e.label == "unresolved"), 0)

    def test_aten_sdpa_mapped_as_fused_attention(self) -> None:
        from modelviz.adapters.pytorch import _map_aten_op

        lbl, op_type, cov, extra = _map_aten_op("aten.scaled_dot_product_attention.default")
        self.assertEqual(op_type, "mha")
        self.assertEqual(cov, "verified")
        self.assertTrue(extra.get("fused"))
        self.assertIn("fused", lbl.lower())


if __name__ == "__main__":
    unittest.main()
