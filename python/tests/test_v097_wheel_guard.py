"""ModelViz 0.9.7 — Wheel binary-format vs platform-tag guard tests."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_setup_module():
    spec = importlib.util.spec_from_file_location("modelviz_setup_guard", ROOT / "setup.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    # Prevent setup() from executing during import check by patching setuptools.setup
    import setuptools

    orig_setup = setuptools.setup
    setuptools.setup = lambda **_kw: None  # type: ignore[assignment]
    try:
        spec.loader.exec_module(mod)
    finally:
        setuptools.setup = orig_setup
    return mod


class TestV097WheelGuard(unittest.TestCase):
    def test_rejects_windows_binary_tagged_as_linux_or_macos(self) -> None:
        mod = _load_setup_module()
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir = Path(tmp) / "windows-x86_64"
            bin_dir.mkdir(parents=True)
            (bin_dir / "modelviz.exe").write_bytes(
                b"MZ\x90\x00" + b"\x00" * 0x38 + b"\x40\x00\x00\x00PE\x00\x00\x64\x86" + b"\x00" * 20
            )

            # Valid Windows tag passes
            matched = mod.validate_binaries_match_platform("win_amd64", Path(tmp))
            self.assertEqual(len(matched), 1)

            # Invalid cross-OS or 'any' tags MUST raise RuntimeError
            for bad_tag in ("manylinux_2_17_x86_64", "macosx_11_0_arm64", "any"):
                with self.assertRaises(RuntimeError, msg=f"Should reject {bad_tag}"):
                    mod.validate_binaries_match_platform(bad_tag, Path(tmp))

    def test_rejects_elf_binary_tagged_as_windows(self) -> None:
        mod = _load_setup_module()
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir = Path(tmp) / "linux-x86_64"
            bin_dir.mkdir(parents=True)
            (bin_dir / "modelviz").write_bytes(
                b"\x7fELF\x02\x01" + b"\x00" * 12 + b"\x3e\x00" + b"\x00" * 44
            )

            self.assertEqual(len(mod.validate_binaries_match_platform("manylinux_2_17_x86_64", Path(tmp))), 1)
            with self.assertRaises(RuntimeError):
                mod.validate_binaries_match_platform("win_amd64", Path(tmp))

    def test_rejects_mixed_os_binaries(self) -> None:
        mod = _load_setup_module()
        with tempfile.TemporaryDirectory() as tmp:
            w = Path(tmp) / "windows-x86_64"
            l = Path(tmp) / "linux-x86_64"
            w.mkdir()
            l.mkdir()
            (w / "modelviz.exe").write_bytes(b"MZ\x90\x00")
            (l / "modelviz").write_bytes(b"\x7fELF")

            with self.assertRaises(RuntimeError):
                mod.validate_binaries_match_platform("win_amd64", Path(tmp))

    def test_detects_architecture_and_rejects_arch_mismatch(self) -> None:
        import struct

        mod = _load_setup_module()
        with tempfile.TemporaryDirectory() as tmp:
            # Synthetic PE with ARM64 machine (0xAA64)
            pe_arm = bytearray(128)
            pe_arm[0:2] = b"MZ"
            struct.pack_into("<I", pe_arm, 0x3C, 0x40)
            pe_arm[0x40:0x44] = b"PE\x00\x00"
            struct.pack_into("<H", pe_arm, 0x44, 0xAA64)
            p_win = Path(tmp) / "windows-arm64"
            p_win.mkdir()
            f_win = p_win / "modelviz.exe"
            f_win.write_bytes(bytes(pe_arm))
            self.assertEqual(mod.detect_binary_os_and_arch(f_win), ("windows", "arm64"))
            with self.assertRaises(RuntimeError):
                mod.validate_binaries_match_platform("win_amd64", Path(tmp))

        with tempfile.TemporaryDirectory() as tmp:
            # Synthetic ELF with AArch64 e_machine (183)
            elf_arm = bytearray(64)
            elf_arm[0:4] = b"\x7fELF"
            elf_arm[5] = 1  # little-endian
            struct.pack_into("<H", elf_arm, 18, 183)
            p_lin = Path(tmp) / "linux-aarch64"
            p_lin.mkdir()
            f_lin = p_lin / "modelviz"
            f_lin.write_bytes(bytes(elf_arm))
            self.assertEqual(mod.detect_binary_os_and_arch(f_lin), ("linux", "arm64"))
            with self.assertRaises(RuntimeError):
                mod.validate_binaries_match_platform("manylinux_2_17_x86_64", Path(tmp))

    def test_real_bundled_windows_binary_is_pe_x86_64(self) -> None:
        mod = _load_setup_module()
        real_exe = ROOT / "python" / "modelviz" / "_bin" / "windows-x86_64" / "modelviz.exe"
        if real_exe.is_file():
            self.assertEqual(mod.detect_binary_os_and_arch(real_exe), ("windows", "x86_64"))

    def test_macho_thin_fat_and_truncated_headers(self) -> None:
        import struct

        mod = _load_setup_module()
        with tempfile.TemporaryDirectory() as tmp:
            # Thin Mach-O 64-bit LE ARM64
            m_arm = bytearray(32)
            m_arm[0:4] = b"\xcf\xfa\xed\xfe"
            struct.pack_into("<I", m_arm, 4, 0x0100000C)
            p_arm = Path(tmp) / "m_arm"
            p_arm.write_bytes(bytes(m_arm))
            self.assertEqual(mod.detect_binary_os_and_arch(p_arm), ("macos", "arm64"))

            # Thin Mach-O 64-bit LE x86_64
            m_x64 = bytearray(32)
            m_x64[0:4] = b"\xcf\xfa\xed\xfe"
            struct.pack_into("<I", m_x64, 4, 0x01000007)
            p_x64 = Path(tmp) / "m_x64"
            p_x64.write_bytes(bytes(m_x64))
            self.assertEqual(mod.detect_binary_os_and_arch(p_x64), ("macos", "x86_64"))

            # Fat/universal Mach-O explicitly identified and rejected for thin arm64 tag
            fat_dir = Path(tmp) / "fat"
            fat_dir.mkdir()
            fat_bin = fat_dir / "modelviz"
            fat_bin.write_bytes(b"\xca\xfe\xba\xbe" + b"\x00" * 28)
            self.assertEqual(mod.detect_binary_os_and_arch(fat_bin), ("macos", "universal_fat"))
            with self.assertRaises(RuntimeError):
                mod.validate_binaries_match_platform("macosx_11_0_arm64", fat_dir)

            # Truncated header rejected as unknown
            trunc = Path(tmp) / "trunc"
            trunc.write_bytes(b"\x7fELF")
            self.assertEqual(mod.detect_binary_os_and_arch(trunc), ("unknown", "unknown"))


if __name__ == "__main__":
    unittest.main()
