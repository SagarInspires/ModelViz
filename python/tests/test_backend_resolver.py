"""Regression tests for cross-platform Rust backend resolution (ModelViz 0.8.1)."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from modelviz.backend import (
    _is_binary_compatible_with_os,
    detect_platform_tag,
    resolve_rust_binary,
)
from modelviz.exceptions import BackendError


class TestBackendResolver(unittest.TestCase):
    def test_detect_platform_tags(self) -> None:
        self.assertEqual(detect_platform_tag("Windows", "AMD64"), "windows-x86_64")
        self.assertEqual(detect_platform_tag("Linux", "x86_64"), "linux-x86_64")
        self.assertEqual(detect_platform_tag("Linux", "aarch64"), "linux-aarch64")
        self.assertEqual(detect_platform_tag("Darwin", "arm64"), "macos-arm64")
        self.assertEqual(detect_platform_tag("Darwin", "x86_64"), "macos-x86_64")

    def test_rejects_wrong_platform_magic_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            win_pe = Path(tmp) / "fake_win.exe"
            win_pe.write_bytes(b"MZ\x90\x00fake")
            linux_elf = Path(tmp) / "fake_linux"
            linux_elf.write_bytes(b"\x7fELF\x02\x01\x01\x00")
            macos_macho = Path(tmp) / "fake_mac"
            macos_macho.write_bytes(b"\xcf\xfa\xed\xfe\x0c\x00")

            self.assertTrue(_is_binary_compatible_with_os(win_pe, system="Windows"))
            self.assertFalse(_is_binary_compatible_with_os(win_pe, system="Linux"))
            self.assertFalse(_is_binary_compatible_with_os(win_pe, system="Darwin"))

            self.assertTrue(_is_binary_compatible_with_os(linux_elf, system="Linux"))
            self.assertFalse(_is_binary_compatible_with_os(linux_elf, system="Windows"))

            self.assertTrue(_is_binary_compatible_with_os(macos_macho, system="Darwin"))
            self.assertFalse(_is_binary_compatible_with_os(macos_macho, system="Linux"))

    def test_broken_modelviz_bin_fails_loudly(self) -> None:
        old = os.environ.get("MODELVIZ_BIN")
        os.environ["MODELVIZ_BIN"] = str(Path(tempfile.gettempdir()) / "definitely_missing_modelviz")
        try:
            with self.assertRaises(BackendError):
                resolve_rust_binary()
        finally:
            if old is None:
                os.environ.pop("MODELVIZ_BIN", None)
            else:
                os.environ["MODELVIZ_BIN"] = old

    def test_incompatible_modelviz_bin_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wrong = Path(tmp) / "wrong_os_bin"
            # Write ELF header when running on Windows, or PE header when on Linux/macOS
            wrong.write_bytes(b"\x7fELF\x02\x01" if os.name == "nt" else b"MZ\x90\x00")
            old = os.environ.get("MODELVIZ_BIN")
            os.environ["MODELVIZ_BIN"] = str(wrong)
            try:
                with self.assertRaises(BackendError) as ctx:
                    resolve_rust_binary()
                self.assertIn("incompatible", str(ctx.exception).lower())
            finally:
                if old is None:
                    os.environ.pop("MODELVIZ_BIN", None)
                else:
                    os.environ["MODELVIZ_BIN"] = old

    def test_resolve_current_host_backend(self) -> None:
        path, source = resolve_rust_binary()
        self.assertTrue(path.is_file())
        self.assertTrue(_is_binary_compatible_with_os(path))
        self.assertTrue(
            source.startswith("packaged:")
            or source.startswith("workspace:")
            or source in {"env:MODELVIZ_BIN", "path"}
        )


if __name__ == "__main__":
    unittest.main()
