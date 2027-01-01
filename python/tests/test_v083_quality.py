"""Quality & numerical reconciliation tests for ModelViz 0.8.3."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from modelviz.adapters.pytorch import _estimate_module_flops
from modelviz.analysis import collapse_to_stage_overview, render_parameter_analysis_svg
from modelviz.ir import EdgeSpec, ModelIR, NodeSpec, ParameterStats, Provenance


class TestV083Quality(unittest.TestCase):
    def test_parameter_chart_reconciles_beyond_max_bars(self) -> None:
        nodes = [
            NodeSpec(
                id=f"l{i}",
                name=f"layer_{i}",
                op="Conv2d",
                op_type="conv2d",
                params=ParameterStats(total=1000 - i * 10, trainable=1000 - i * 10),
            )
            for i in range(25)
        ]
        expected_total = sum(n.params.total for n in nodes)
        ir = ModelIR(name="ManyLayers", family="cnn", nodes=nodes, provenance=Provenance("t", "1", "s"))
        svg = render_parameter_analysis_svg(ir, style="scientific", max_bars=14)
        self.assertIn(f"{expected_total:,}", svg)
        self.assertIn("Other (11 layers)", svg)
        self.assertIn("reconciled 100%", svg)

    def test_stage_overview_preserves_params_and_shrinks_nodes(self) -> None:
        nodes = [NodeSpec(id="input", name="x", op="Input", op_type="input")]
        edges = []
        prev = "input"
        expected_params = 0
        expected_flops = 0
        for stage in range(1, 5):
            for b in range(6):
                nid = f"layer{stage}_{b}"
                p = 100_000 * stage
                fl = 500_000 * stage
                expected_params += p
                expected_flops += fl
                nodes.append(
                    NodeSpec(
                        id=nid,
                        name=f"layer{stage}.{b}.conv",
                        op="Conv2d",
                        op_type="conv2d",
                        group=f"layer{stage}.{b}",
                        params=ParameterStats(total=p, trainable=p),
                        extra={"execution": {"flops": fl}},
                    )
                )
                edges.append(EdgeSpec(id=f"e_{nid}", source=prev, target=nid))
                prev = nid
        nodes.append(NodeSpec(id="output", name="out", op="Output", op_type="output"))
        edges.append(EdgeSpec(id="e_out", source=prev, target="output"))

        ir = ModelIR(name="BigResNet", family="cnn", nodes=nodes, edges=edges, inputs=["input"], outputs=["output"])
        overview = collapse_to_stage_overview(ir)
        self.assertLess(len(overview.nodes), 10)
        got_params = sum(n.params.total for n in overview.nodes)
        got_flops = sum(int(n.extra.get("execution", {}).get("flops", 0)) for n in overview.nodes)
        self.assertEqual(got_params, expected_params)
        self.assertEqual(got_flops, expected_flops)

    def test_conv2d_and_linear_flops_convention(self) -> None:
        conv = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        # 2 * (1 * 64 * 112 * 112 * 3 * 7 * 7)
        self.assertEqual(_estimate_module_flops(conv, (1, 64, 112, 112)), 236_027_904)
        lin = nn.Linear(512, 1000)
        self.assertEqual(_estimate_module_flops(lin, (1, 1000)), 1_024_000)


if __name__ == "__main__":
    unittest.main()
