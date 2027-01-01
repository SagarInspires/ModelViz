"""Tests for ModelViz 0.9.1 Figure Intelligence, Atlas/Paper styles & quality evaluator."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import modelviz
from modelviz import EdgeSpec, ModelIR, NodeSpec, Provenance
from modelviz.analysis import (
    SCIENTIFIC_THEMES,
    AttentionRecord,
    evaluate_svg_quality,
    render_attention_arcs_svg,
)


class TestV091FigureIntelligence(unittest.TestCase):
    def test_scientific_themes_catalog(self) -> None:
        self.assertGreaterEqual(len(SCIENTIFIC_THEMES), 7)
        for name, theme in SCIENTIFIC_THEMES.items():
            self.assertEqual(theme.name, name)
            self.assertTrue(theme.bg.startswith("#"))
            self.assertTrue(theme.accent.startswith("#"))

    def test_atlas_and_paper_styles_end_to_end(self) -> None:
        ir = ModelIR(
            name="TinyVit",
            family="transformer",
            provenance=Provenance("test", "0.9.1", "static"),
            nodes=[
                NodeSpec(id="in", name="Tokens", op="Input", op_type="input"),
                NodeSpec(id="mha", name="Attn", op="MHA", op_type="mha", extra={"heads": 4, "head_dim": 16}),
                NodeSpec(id="add", name="Add", op="Add", op_type="add"),
                NodeSpec(id="out", name="Hidden", op="Output", op_type="output"),
            ],
            edges=[
                EdgeSpec(id="e1", source="in", target="mha"),
                EdgeSpec(id="e2", source="mha", target="add"),
                EdgeSpec(id="e3", source="in", target="add", kind="residual_skip"),
                EdgeSpec(id="e4", source="add", target="out"),
            ],
            inputs=["in"],
            outputs=["out"],
        )
        for style in ("atlas", "paper"):
            rep = modelviz.draw(ir, style=style)
            q = evaluate_svg_quality(rep.svg)
            self.assertTrue(q.xml_valid, f"{style} produced invalid XML")
            self.assertTrue(q.has_caption)
            self.assertGreaterEqual(q.score, 90)
            self.assertIn("well_formed_xml", q.verified_checks)
            self.assertTrue(len(q.requires_human_review) >= 1)

    def test_attention_arcs_svg_renders(self) -> None:
        rec = AttentionRecord(
            layer_name="layer5.attn",
            num_heads=2,
            seq_len=3,
            head_entropies=[0.5, 0.7],
            matrices=[
                [[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6]],
                [[0.5, 0.4, 0.1], [0.3, 0.4, 0.3], [0.1, 0.1, 0.8]],
            ],
        )
        svg = render_attention_arcs_svg("MiniBERT", rec, tokens=["The", "law", "is"])
        q = evaluate_svg_quality(svg)
        self.assertTrue(q.xml_valid)
        self.assertIn("The", svg)
        self.assertIn("law", svg)

    def test_quality_evaluator_catches_invalid_xml_and_oob(self) -> None:
        bad = evaluate_svg_quality("<svg><broken>")
        self.assertFalse(bad.xml_valid)
        self.assertEqual(bad.score, 0)

        oob = evaluate_svg_quality(
            '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100">'
            '<rect x="90" y="0" width="50" height="20"/></svg>'
        )
        self.assertEqual(oob.out_of_canvas_count, 1)


if __name__ == "__main__":
    unittest.main()
