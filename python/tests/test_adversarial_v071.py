"""Independent adversarial bypass tests for ModelViz 0.7.1."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import modelviz
from modelviz import ModelIR, NodeSpec, Provenance
from modelviz.backend import _minimal_env, find_rust_binary
from modelviz.exceptions import ExtractionError


class TestAdversarialV071(unittest.TestCase):
    def test_rejects_renamed_pickle_magic_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_onnx = Path(tmp) / "renamed_pickle.onnx"
            fake_onnx.write_bytes(b"\x80\x04\x95\x10\x00\x00\x00\x00fake")
            with self.assertRaises(ExtractionError) as ctx:
                modelviz.draw(fake_onnx)
            self.assertIn("pickle", str(ctx.exception).lower())

    def test_rejects_renamed_pytorch_zip_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_zip = Path(tmp) / "renamed_checkpoint.onnx"
            fake_zip.write_bytes(b"PK\x03\x04\x14\x00\x00\x00fake_zip_data")
            with self.assertRaises(ExtractionError) as ctx:
                modelviz.draw(fake_zip)
            self.assertIn("zip", str(ctx.exception).lower())

    def test_minimal_env_strips_parent_secrets(self) -> None:
        old = os.environ.get("MODELVIZ_TEST_SECRET_TOKEN")
        os.environ["MODELVIZ_TEST_SECRET_TOKEN"] = "super-secret-value"
        try:
            clean_env = _minimal_env()
            self.assertNotIn("MODELVIZ_TEST_SECRET_TOKEN", clean_env)
        finally:
            if old is None:
                os.environ.pop("MODELVIZ_TEST_SECRET_TOKEN", None)
            else:
                os.environ["MODELVIZ_TEST_SECRET_TOKEN"] = old

    def test_malformed_json_inputs_do_not_panic_rust(self) -> None:
        binary = find_rust_binary()
        cases = [
            "",
            "{",
            "{\"name\": \"x\", \"nodes\": [{\"id\": \"a\", \"id\": \"a\"}], \"edges\": [{\"id\": \"e1\", \"source\": \"missing\", \"target\": \"missing\"}]}",
            "{\"name\": \"\\uZZZZ\"}",
            "{\"name\": 12345}",
            "null",
            "[]",
        ]
        for payload in cases:
            proc = subprocess.run(
                [str(binary), "validate-ir", "-"],
                input=payload,
                text=True,
                encoding="utf-8",
                capture_output=True,
                check=False,
                timeout=10,
                env=_minimal_env(),
            )
            self.assertNotEqual(proc.returncode, 0, f"expected error for payload: {payload!r}")
            self.assertNotIn("panicked", proc.stderr.lower())

    def test_multi_context_xss_in_svg_and_html(self) -> None:
        payloads = [
            '" onmouseover="alert(1)',
            "' onload='alert(2)",
            "javascript:alert(3)",
            "</script><svg onload=alert(4)>",
            "<foreignObject><body onload=alert(5)></foreignObject>",
        ]
        for p in payloads:
            ir = ModelIR(
                name=p,
                family="generic",
                provenance=Provenance("adv", "1.0", "static"),
                nodes=[NodeSpec(id="n1", name=p, op=p, op_type="custom")],
            )
            rep = modelviz.draw(ir, include_html=True)
            self.assertNotIn("<svg onload=", rep.svg)
            self.assertNotIn("<foreignObject>", rep.svg)
            self.assertNotIn("onmouseover=\"alert(1)\"", rep.svg)
            assert rep.html is not None
            self.assertNotIn("</script><svg onload=", rep.html)
            self.assertNotIn("innerHTML", rep.html)
            self.assertIn("Content-Security-Policy", rep.html)


if __name__ == "__main__":
    unittest.main()
