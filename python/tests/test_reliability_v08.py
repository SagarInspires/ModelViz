"""Reliability, determinism, lifecycle, scalability & concurrency tests (ModelViz 0.8)."""

from __future__ import annotations

import concurrent.futures
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import modelviz
from modelviz import EdgeSpec, ModelIR, NodeSpec, Provenance


def _make_chain_ir(n: int) -> ModelIR:
    nodes = [
        NodeSpec(id=f"n{i}", name=f"Layer{i}", op="Linear", op_type="linear")
        for i in range(n)
    ]
    edges = [
        EdgeSpec(id=f"e{i}", source=f"n{i}", target=f"n{i + 1}")
        for i in range(n - 1)
    ]
    return ModelIR(
        name=f"Chain_{n}",
        family="generic",
        provenance=Provenance("bench", "0.8", "synthetic"),
        nodes=nodes,
        edges=edges,
        inputs=["n0"],
        outputs=[f"n{n - 1}"],
    )


class TestReliabilityV08(unittest.TestCase):
    def test_deterministic_svg_output(self) -> None:
        ir = _make_chain_ir(25)
        r1 = modelviz.draw(ir, style="scientific")
        r2 = modelviz.draw(ir, style="scientific")
        self.assertEqual(r1.svg, r2.svg)
        self.assertEqual(r1.to_json(), r2.to_json())

    def test_repeated_visualize_never_accumulates_hooks(self) -> None:
        model = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(8, 2),
        )
        x = torch.randn(1, 1, 16, 16)
        model.train(True)
        for _ in range(10):
            _ = modelviz.visualize(model, input_data=x, outputs=("architecture", "activations"))
        self.assertTrue(model.training)
        for mod in model.modules():
            self.assertEqual(len(mod._forward_hooks), 0)

    def test_concurrent_rendering_is_thread_safe(self) -> None:
        irs = [_make_chain_ir(20 + i) for i in range(8)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(modelviz.draw, ir, style="modern") for ir in irs]
            results = [f.result(timeout=30) for f in futures]
        for ir, rep in zip(irs, results):
            self.assertIn(ir.name, rep.svg)
            self.assertTrue(rep.svg.startswith("<svg "))

    def test_atomic_save_leaves_no_temp_files(self) -> None:
        rep = modelviz.draw(_make_chain_ir(10), style="technical")
        with tempfile.TemporaryDirectory() as tmp:
            p = rep.save(Path(tmp) / "out.svg")
            self.assertTrue(p.is_file())
            self.assertEqual(list(Path(tmp).glob("*.tmp")), [])

    def test_large_graph_1000_nodes_validates_and_renders(self) -> None:
        ir = _make_chain_ir(1000)
        rep = modelviz.draw(ir, style="scientific")
        self.assertTrue(rep.validation is not None and rep.validation["is_valid"])
        self.assertIn("Chain_1000", rep.svg)


if __name__ == "__main__":
    unittest.main()
