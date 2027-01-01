"""ModelViz 0.9.5 — Layout Integrity & Public API Audit Tests."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import modelviz
from modelviz.cli import collect_doctor_report


class TestV095LayoutAndApi(unittest.TestCase):
    def test_public_api_exports_exist_and_callable(self) -> None:
        for sym in modelviz.__all__:
            self.assertTrue(hasattr(modelviz, sym), f"Missing public export: {sym}")
        for fn_name in ("draw", "validate", "compare", "research_report", "visualize", "inspect"):
            self.assertTrue(callable(getattr(modelviz, fn_name)), f"{fn_name} must be callable")
        self.assertIsInstance(modelviz.__version__, str)

    def test_doctor_report_has_required_keys(self) -> None:
        rep = collect_doctor_report()
        for key in ("modelviz_version", "python_version", "platform", "rust_backend"):
            self.assertIn(key, rep)

    def test_inferred_unet_does_not_fabricate_positional_skips(self) -> None:
        # Graph with descending->min->ascending spatial H, family=unet, NO encoder/decoder groups,
        # and NO direct encoder->decoder skip edges. Must NOT emit fabricated "copy & concat".
        from modelviz.backend import render_ir_via_rust

        ir = {
            "schema_version": "1.0",
            "name": "NoSkipUNet",
            "framework": "representative",
            "family": "unet",
            "provenance": {"framework": "pytorch", "framework_version": "2.0", "extraction_mode": "static_fx"},
            "nodes": [
                {"id": "e1", "name": "enc1", "op": "Conv2d", "op_type": "conv2d", "outputs": [{"name": "e1", "shape": [1, 16, 64, 64], "dtype": "float32"}]},
                {"id": "e2", "name": "enc2", "op": "Conv2d", "op_type": "conv2d", "outputs": [{"name": "e2", "shape": [1, 32, 32, 32], "dtype": "float32"}]},
                {"id": "b", "name": "bot", "op": "Conv2d", "op_type": "conv2d", "outputs": [{"name": "b", "shape": [1, 64, 16, 16], "dtype": "float32"}]},
                {"id": "d2", "name": "dec2", "op": "Conv2d", "op_type": "conv2d", "outputs": [{"name": "d2", "shape": [1, 32, 32, 32], "dtype": "float32"}]},
                {"id": "d1", "name": "dec1", "op": "Conv2d", "op_type": "conv2d", "outputs": [{"name": "d1", "shape": [1, 16, 64, 64], "dtype": "float32"}]},
            ],
            "edges": [
                {"id": "ed0", "source": "e1", "target": "e2", "kind": "data_flow"},
                {"id": "ed1", "source": "e2", "target": "b", "kind": "data_flow"},
                {"id": "ed2", "source": "b", "target": "d2", "kind": "data_flow"},
                {"id": "ed3", "source": "d2", "target": "d1", "kind": "data_flow"},
            ],
            "groups": [],
        }
        svg = render_ir_via_rust(ir, style="atlas")
        self.assertNotIn("copy &amp; concat", svg)
        self.assertIn("Inferred encoder-decoder stages", svg)

    def test_multimodal_unresolved_edges_route_as_curved_arcs(self) -> None:
        from modelviz.backend import render_ir_via_rust

        ir = {
            "schema_version": "1.0",
            "name": "ParallelMM",
            "framework": "representative",
            "family": "generic",
            "provenance": {"framework": "pytorch", "framework_version": "2.0", "extraction_mode": "module_hierarchy_fallback"},
            "nodes": [
                {"id": "input", "name": "Input", "op": "Input", "op_type": "input"},
                {"id": "img_enc", "name": "img_enc", "op": "Sequential", "op_type": "custom"},
                {"id": "txt_enc", "name": "txt_enc", "op": "Linear", "op_type": "linear"},
                {"id": "fusion", "name": "fusion", "op": "Linear", "op_type": "linear"},
                {"id": "output", "name": "Output", "op": "Output", "op_type": "output"},
            ],
            "edges": [
                {"id": "e1", "source": "input", "target": "img_enc", "kind": "data_flow", "label": "unresolved"},
                {"id": "e2", "source": "input", "target": "txt_enc", "kind": "data_flow", "label": "unresolved"},
                {"id": "e3", "source": "input", "target": "fusion", "kind": "data_flow", "label": "unresolved"},
                {"id": "e4", "source": "img_enc", "target": "output", "kind": "data_flow", "label": "unresolved"},
                {"id": "e5", "source": "txt_enc", "target": "output", "kind": "data_flow", "label": "unresolved"},
                {"id": "e6", "source": "fusion", "target": "output", "kind": "data_flow", "label": "unresolved"},
            ],
            "groups": [],
        }
        svg = render_ir_via_rust(ir, style="atlas")
        self.assertIn("unresolved", svg)
        # Non-adjacent fan-out/fan-in edges must be curved cubic Bezier paths, not stacked lines
        self.assertIn(" C ", svg)


if __name__ == "__main__":
    unittest.main()
