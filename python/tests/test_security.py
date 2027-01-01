"""Adversarial security regression tests for ModelViz 0.7."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import modelviz
from modelviz import ModelIR, NodeSpec, Provenance
from modelviz.exceptions import ExtractionError


class TestSecurityHardening(unittest.TestCase):
    def test_refuses_pickle_checkpoint_paths(self) -> None:
        for ext in (".pt", ".pth", ".pkl", ".pickle"):
            with self.assertRaises(ExtractionError) as ctx:
                modelviz.draw(f"untrusted_model{ext}")
            self.assertIn("pickle", str(ctx.exception).lower())

    def test_svg_and_html_escape_xss_payloads(self) -> None:
        payload = "</script><script>alert('xss')</script><img src=x onerror=alert(1)>"
        ir = ModelIR(
            name=payload,
            family="generic",
            provenance=Provenance("adv-test", "1.0", "static"),
            nodes=[
                NodeSpec(id="in", name=payload, op="Input", op_type="input"),
                NodeSpec(id="out", name="Output", op="Output", op_type="output"),
            ],
            inputs=["in"],
            outputs=["out"],
        )
        report = modelviz.draw(ir, style="modern", include_html=True)
        self.assertNotIn("<script>alert('xss')</script>", report.svg)
        self.assertNotIn("<img src=x onerror=", report.svg)
        assert report.html is not None
        self.assertIn("Content-Security-Policy", report.html)
        self.assertNotIn("</script><script>alert('xss')", report.html)
        self.assertNotIn("innerHTML", report.html)

        deep_rep = modelviz.visualize(ir, outputs=("architecture",), style="scientific")
        html_out = deep_rep.files["report.html"]
        self.assertIn("Content-Security-Policy", html_out)
        self.assertNotIn("<script>alert('xss')", html_out)

    def test_deeply_nested_ir_rejected_cleanly(self) -> None:
        from modelviz.backend import find_rust_binary
        import subprocess

        binary = find_rust_binary()
        deep = "[" * 128 + "]" * 128
        proc = subprocess.run(
            [str(binary), "validate-ir", "-"],
            input=deep,
            text=True,
            capture_output=True,
            check=False,
            timeout=10,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("depth", proc.stderr.lower())


if __name__ == "__main__":
    unittest.main()
