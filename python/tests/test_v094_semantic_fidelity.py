"""Regression tests for ModelViz 0.9.4 semantic fidelity fixes."""

from __future__ import annotations

import unittest

from modelviz.analysis.quality import evaluate_svg_quality

try:
    import torch
    import torch.nn as nn

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


@unittest.skipUnless(_HAS_TORCH, "PyTorch not installed")
class TestV094SemanticFidelity(unittest.TestCase):
    def test_multimodal_fallback_never_fabricates_serial_edges(self) -> None:
        from modelviz.adapters.pytorch import extract_pytorch_model

        class DynamicMultimodal(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.img_enc = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.AdaptiveAvgPool2d(1), nn.Flatten())
                self.txt_enc = nn.Linear(16, 8)
                self.fusion = nn.Linear(16, 4)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                img_f = self.img_enc(x)
                txt_f = self.txt_enc(torch.zeros(x.shape[0], 16, device=x.device))
                return self.fusion(torch.cat([img_f, txt_f], dim=1))

        ir = extract_pytorch_model(DynamicMultimodal().eval(), input_shape=(1, 3, 16, 16))
        self.assertIn(ir.provenance.extraction_mode, {"torch_export", "module_hierarchy_fallback"})
        # Must NOT contain fabricated sibling-to-sibling edges between parallel branches!
        pairs = {(e.source, e.target) for e in ir.edges}
        self.assertNotIn(("img_enc", "txt_enc"), pairs)
        if ir.provenance.extraction_mode == "module_hierarchy_fallback":
            self.assertNotIn(("txt_enc", "fusion"), pairs)
            for e in ir.edges:
                self.assertEqual(e.label, "unresolved")
                self.assertTrue(e.source == "input" or e.target == "output")
        else:
            # Verify fallback mode also never fabricates serial edges when no sample shape is given
            ir_fb = extract_pytorch_model(DynamicMultimodal().eval(), input_shape=None)
            self.assertEqual(ir_fb.provenance.extraction_mode, "module_hierarchy_fallback")
            fb_pairs = {(e.source, e.target) for e in ir_fb.edges}
            self.assertNotIn(("img_enc", "txt_enc"), fb_pairs)
            self.assertNotIn(("txt_enc", "fusion"), fb_pairs)

    def test_transformer_filters_mha_getitem_and_fixes_residual_edge(self) -> None:
        from modelviz.adapters.pytorch import extract_pytorch_model

        class MiniTrans(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed = nn.Linear(16, 32)
                self.attn = nn.MultiheadAttention(32, num_heads=4, batch_first=True)
                self.norm1 = nn.LayerNorm(32)
                self.ffn = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))
                self.norm2 = nn.LayerNorm(32)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = self.embed(x)
                a, _ = self.attn(h, h, h)
                h = self.norm1(h + a)
                return self.norm2(h + self.ffn(h))

        ir = extract_pytorch_model(MiniTrans().eval(), input_shape=(1, 8, 16))
        names = {n.name for n in ir.nodes}
        self.assertNotIn("getitem", names)

        # Every binary add node must have AT MOST 1 residual_skip incoming edge (never both!)
        add_ids = {n.id for n in ir.nodes if n.op_type == "add"}
        self.assertEqual(len(add_ids), 2)
        for aid in add_ids:
            incoming = [e for e in ir.edges if e.target == aid]
            skips = [e for e in incoming if e.kind == "residual_skip"]
            main = [e for e in incoming if e.kind == "data_flow"]
            self.assertEqual(len(skips), 1, f"Expected 1 skip for {aid}, got {incoming}")
            self.assertEqual(len(main), 1, f"Expected 1 main-path edge for {aid}, got {incoming}")

    def test_quality_report_separates_dimensions(self) -> None:
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="200" viewBox="0 0 400 200">'
            '<defs><marker id="a"/></defs>'
            '<rect x="10" y="10" width="80" height="40"/>'
            '<line x1="90" y1="30" x2="150" y2="30" marker-end="url(#a)"/>'
            '<text x="20" y="35" font-size="11">Layer</text>'
            '<text x="20" y="180" font-size="10">Figure 1: Sample</text>'
            '</svg>'
        )
        rep = evaluate_svg_quality(svg)
        self.assertEqual(rep.svg_validity, "valid")
        self.assertEqual(rep.layout_quality, "good")
        self.assertEqual(rep.label_readability, "good")
        self.assertEqual(rep.graph_fidelity, "not_assessed_by_svg_check")


if __name__ == "__main__":
    unittest.main()
