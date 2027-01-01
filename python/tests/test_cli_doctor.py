"""Tests for ModelViz 0.6 packaging, binary resolution, and doctor CLI."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import modelviz
from modelviz.backend import resolve_rust_binary
from modelviz.cli import collect_doctor_report


class TestPackagingAndDoctor(unittest.TestCase):
    def test_version_matches_release(self) -> None:
        self.assertEqual(modelviz.__version__, "0.9.20")

    def test_resolve_rust_binary_returns_existing_file(self) -> None:
        path, source = resolve_rust_binary()
        self.assertTrue(path.is_file())
        self.assertTrue(
            source.startswith("packaged:")
            or source.startswith("workspace:")
            or source in {"env:MODELVIZ_BIN", "path"}
        )

    def test_doctor_report_structure(self) -> None:
        report = collect_doctor_report()
        self.assertTrue(report["rust_backend"]["available"])
        self.assertEqual(report["render_formats"], ["svg", "html", "json"])
        self.assertTrue(report["cwd_writable"])

    def test_python_m_modelviz_cli(self) -> None:
        env = {"PYTHONPATH": str(ROOT / "python")}
        v = subprocess.run(
            [sys.executable, "-m", "modelviz", "--version"],
            text=True,
            capture_output=True,
            check=False,
            env={**__import__("os").environ, **env},
        )
        self.assertEqual(v.returncode, 0)
        self.assertIn("0.9.20", v.stdout)

        d = subprocess.run(
            [sys.executable, "-m", "modelviz", "doctor", "--json"],
            text=True,
            capture_output=True,
            check=False,
            env={**__import__("os").environ, **env},
        )
        self.assertEqual(d.returncode, 0)
        parsed = json.loads(d.stdout)
        self.assertTrue(parsed["rust_backend"]["available"])


if __name__ == "__main__":
    unittest.main()
