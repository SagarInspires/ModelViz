"""ModelViz 0.9.19 — Semantic edge classification & residual integrity tests."""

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
class TestV0919AddSemantics(unittest.TestCase):
    def test_ordinary_parallel_add_not_classified_as_residual(self) -> None:
        from modelviz.adapters.pytorch import _extract_via_torch_export
        from modelviz.ir import ModelIR, Provenance

        class TwoBranchAdd(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.a = nn.Linear(8, 8)
                self.b = nn.Linear(8, 8)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                buf = x.clone()
                buf[:, 0] = buf[:, 0]
                return self.a(buf) + self.b(buf)

        m = TwoBranchAdd().eval()
        ir = ModelIR(name="TwoBranchAdd", family="generic", provenance=Provenance("pytorch", torch.__version__, "torch_export"))
        ok = _extract_via_torch_export(m, torch.randn(1, 8), ir, torch, set())
        self.assertTrue(ok)
        adds = [n for n in ir.nodes if n.op_type == "add"]
        self.assertEqual(len(adds), 1)
        self.assertIn(adds[0].extra.get("add_role"), {None, "unknown_add_role"})
        self.assertEqual([e for e in ir.edges if e.target == adds[0].id and e.kind == "residual_skip"], [])

    def test_genuine_diamond_residual_classified_verified(self) -> None:
        from modelviz.adapters.pytorch import _extract_via_torch_export
        from modelviz.ir import ModelIR, Provenance

        class TrueResidual(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc = nn.Linear(8, 8)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + self.fc(x)

        m = TrueResidual().eval()
        ir = ModelIR(name="TrueResidual", family="generic", provenance=Provenance("pytorch", torch.__version__, "torch_export"))
        ok = _extract_via_torch_export(m, torch.randn(1, 8), ir, torch, set())
        self.assertTrue(ok)
        adds = [n for n in ir.nodes if n.op_type == "add"]
        self.assertEqual(len(adds), 1)
        self.assertEqual(adds[0].extra.get("add_role"), "verified_residual")
        skips = [e for e in ir.edges if e.target == adds[0].id and e.kind == "residual_skip"]
        self.assertEqual(len(skips), 1)
        self.assertEqual(skips[0].label, "residual")

    def test_identical_operand_add_not_classified_as_residual(self) -> None:
        from modelviz.adapters.pytorch import _extract_via_torch_export
        from modelviz.ir import ModelIR, Provenance

        class DoubleSelf(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc = nn.Linear(8, 8)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = self.fc(x)
                return h + h

        m = DoubleSelf().eval()
        ir = ModelIR(name="DoubleSelf", family="generic", provenance=Provenance("pytorch", torch.__version__, "torch_export"))
        ok = _extract_via_torch_export(m, torch.randn(1, 8), ir, torch, set())
        self.assertTrue(ok)
        adds = [n for n in ir.nodes if n.op_type == "add"]
        self.assertEqual(len(adds), 1)
        self.assertIn(adds[0].extra.get("add_role"), {None, "unknown_add_role"})
        self.assertEqual([e for e in ir.edges if e.target == adds[0].id and e.kind == "residual_skip"], [])

    def test_independent_accumulation_not_classified_as_residual(self) -> None:
        from modelviz.adapters.pytorch import _extract_via_torch_export
        from modelviz.ir import ModelIR, Provenance

        class SeqAccum(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.a = nn.Linear(8, 8)
                self.b = nn.Linear(8, 8)
                self.c = nn.Linear(8, 8)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                mid = self.a(x) + self.b(x)
                return mid + self.c(x)

        m = SeqAccum().eval()
        ir = ModelIR(name="SeqAccum", family="generic", provenance=Provenance("pytorch", torch.__version__, "torch_export"))
        ok = _extract_via_torch_export(m, torch.randn(1, 8), ir, torch, set())
        self.assertTrue(ok)
        adds = [n for n in ir.nodes if n.op_type == "add"]
        self.assertEqual(len(adds), 2)
        for a_node in adds:
            self.assertEqual(a_node.extra.get("add_role"), "unknown_add_role")
            self.assertEqual([e for e in ir.edges if e.target == a_node.id and e.kind == "residual_skip"], [])


if __name__ == "__main__":
    unittest.main()
