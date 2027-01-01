"""Analytical semantic integrity tests for ModelViz 0.8.4."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from modelviz.adapters.pytorch import _estimate_module_flops, extract_pytorch_model
from modelviz.analysis import collapse_to_stage_overview
from modelviz.ir import EdgeSpec, ModelIR, NodeSpec, ParameterStats


class TestV084Semantics(unittest.TestCase):
    def test_preserves_distinct_edge_kinds_and_internal_shortcuts(self) -> None:
        nodes = [
            NodeSpec(id="input", name="x", op="Input", op_type="input"),
            NodeSpec(id="s1_c1", name="stage1.c1", op="Conv2d", op_type="conv2d", group="stage1"),
            NodeSpec(id="s1_c2", name="stage1.c2", op="Conv2d", op_type="conv2d", group="stage1"),
            NodeSpec(id="s1_add", name="stage1.add", op="Add", op_type="add", group="stage1"),
            NodeSpec(id="s2_c1", name="stage2.c1", op="Conv2d", op_type="conv2d", group="stage2"),
            NodeSpec(id="output", name="y", op="Output", op_type="output"),
        ]
        # Pad with harmless nodes so len(nodes) > max_nodes
        for i in range(14):
            nodes.append(
                NodeSpec(id=f"s1_p{i}", name=f"stage1.p{i}", op="ReLU", op_type="activation", group="stage1")
            )
        edges = [
            EdgeSpec(id="e0", source="input", target="s1_c1", kind="data_flow"),
            EdgeSpec(id="e1", source="s1_c1", target="s1_c2", kind="data_flow"),
            EdgeSpec(id="e2", source="s1_c2", target="s1_add", kind="data_flow"),
            EdgeSpec(id="e3", source="s1_c1", target="s1_add", kind="residual_skip"),
            # Two DISTINCT edge kinds between stage1 and stage2
            EdgeSpec(id="e4", source="s1_add", target="s2_c1", kind="data_flow"),
            EdgeSpec(id="e5", source="s1_add", target="s2_c1", kind="residual_skip"),
            EdgeSpec(id="e6", source="s2_c1", target="output", kind="data_flow"),
        ]
        ir = ModelIR(name="SemanticTest", family="cnn", nodes=nodes, edges=edges, inputs=["input"], outputs=["output"])
        ov = collapse_to_stage_overview(ir, max_nodes=10)

        s1 = next(n for n in ov.nodes if n.id == "stage_stage1")
        self.assertEqual(s1.op_type, "residual_block")
        self.assertEqual(s1.metadata["internal_edges"], "3")
        self.assertEqual(s1.metadata["internal_residual_edges"], "1")

        # Both distinct edge kinds MUST survive collapse
        s1_to_s2_kinds = {
            e.kind for e in ov.edges if e.source == "stage_stage1" and e.target == "s2_c1"
        }
        self.assertEqual(s1_to_s2_kinds, {"data_flow", "residual_skip"})

    def test_edge_multiplicity_annotated(self) -> None:
        nodes = [
            NodeSpec(id=f"a{i}", name=f"enc.{i}", op="Conv2d", op_type="conv2d", group="enc")
            for i in range(6)
        ] + [
            NodeSpec(id=f"b{i}", name=f"dec.{i}", op="Conv2d", op_type="conv2d", group="dec")
            for i in range(6)
        ]
        edges = [
            EdgeSpec(id="s1", source="a0", target="b0", kind="skip_concat"),
            EdgeSpec(id="s2", source="a1", target="b1", kind="skip_concat"),
        ]
        ir = ModelIR(name="MultTest", family="unet", nodes=nodes, edges=edges)
        ov = collapse_to_stage_overview(ir, max_nodes=4)
        self.assertEqual(len(ov.edges), 1)
        self.assertEqual(ov.edges[0].label, "×2")

    def test_grouped_depthwise_and_convtranspose2d_flops(self) -> None:
        # Grouped Conv2d: groups=2
        gconv = nn.Conv2d(8, 16, kernel_size=3, padding=1, groups=2, bias=False)
        # 2 * 1 * 16 * 4 * 4 * (8/2) * 3 * 3 = 18,432
        self.assertEqual(_estimate_module_flops(gconv, (1, 16, 4, 4)), 18_432)

        # Depthwise Conv2d: groups=in_channels
        dw = nn.Conv2d(8, 8, kernel_size=3, padding=1, groups=8, bias=False)
        # 2 * 1 * 8 * 4 * 4 * 1 * 3 * 3 = 2,304
        self.assertEqual(_estimate_module_flops(dw, (1, 8, 4, 4)), 2_304)

        # ConvTranspose2d uses INPUT spatial shape (H_in=4, W_in=4)
        ct = nn.ConvTranspose2d(16, 8, kernel_size=2, stride=2, bias=False)
        # 2 * 1 * 16 * 4 * 4 * 8 * 2 * 2 = 16,384
        self.assertEqual(
            _estimate_module_flops(ct, (1, 8, 8, 8), in_shape=(1, 16, 4, 4)),
            16_384,
        )

        # Batched sequence Linear: (2, 10, 32) -> (2, 10, 64)
        lin = nn.Linear(32, 64)
        # 2 * (2 * 10) * 32 * 64 = 81,920
        self.assertEqual(_estimate_module_flops(lin, (2, 10, 64)), 81_920)

    def test_shared_module_counts_params_once_flops_twice(self) -> None:
        class Shared(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc = nn.Linear(8, 8, bias=True)  # 8*8 + 8 = 72 params

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.fc(self.fc(x))

        m = Shared()
        ir = extract_pytorch_model(m, input_shape=(1, 8))
        unique_params = sum(n.params.total for n in ir.nodes if not n.params.shared)
        total_flops = sum(
            int(n.extra["execution"]["flops"])
            for n in ir.nodes
            if isinstance(n.extra.get("execution"), dict) and "flops" in n.extra["execution"]
        )
        self.assertEqual(unique_params, 72)
        # Executed twice: 2 * (2 * 8 * 8) = 256 FLOPs
        self.assertEqual(total_flops, 256)

    def test_buffers_excluded_and_frozen_split_exact(self) -> None:
        class WithFrozenAndBuffer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(4, 4)  # 20 params (frozen)
                self.fc2 = nn.Linear(4, 2)  # 10 params (trainable)
                for p in self.fc1.parameters():
                    p.requires_grad = False
                self.register_buffer("running_stat", torch.zeros(100))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.fc2(self.fc1(x))

        ir = extract_pytorch_model(WithFrozenAndBuffer())
        total = sum(n.params.total for n in ir.nodes if not n.params.shared)
        trainable = sum(n.params.trainable for n in ir.nodes if not n.params.shared)
        frozen = total - trainable
        self.assertEqual(total, 30)
        self.assertEqual(trainable, 10)
        self.assertEqual(frozen, 20)


if __name__ == "__main__":
    unittest.main()
