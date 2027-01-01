"""Platform-aware wheel tagging & binary-format integrity guard for ModelViz.

ModelViz ships a precompiled native Rust executable inside
``modelviz/_bin/<os>-<arch>/``. A wheel that contains a native executable:
1. MUST carry a platform-specific wheel tag (never ``py3-none-any``).
2. MUST contain ONLY executables whose binary format (PE / ELF / Mach-O)
   matches the declared wheel platform tag (prevents accidental mislabeling
   via ``MODELVIZ_PLAT_TAG`` or stale cross-OS artifacts).
"""

from __future__ import annotations

import os
import sysconfig
from pathlib import Path

from setuptools import setup

ROOT = Path(__file__).resolve().parent
BIN_ROOT = ROOT / "python" / "modelviz" / "_bin"

_MACHO_MAGICS = {
    b"\xfe\xed\xfa\xce",
    b"\xfe\xed\xfa\xcf",
    b"\xce\xfa\xed\xfe",
    b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",
}


def find_packaged_binaries(bin_root: Path | None = None) -> list[Path]:
    root = bin_root if bin_root is not None else BIN_ROOT
    if not root.is_dir():
        return []
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.name in {"modelviz", "modelviz.exe"}
    )


def detect_binary_os_and_arch(path: Path) -> tuple[str, str]:
    """Returns (os_name, arch) from executable headers using pure stdlib parsing."""
    import struct

    with path.open("rb") as fh:
        data = fh.read(512)
    if len(data) < 20:
        return ("unknown", "unknown")

    # Windows PE (MZ header -> e_lfanew -> PE\0\0 -> COFF Machine)
    if data[:2] == b"MZ" and len(data) >= 0x40:
        pe_off = struct.unpack_from("<I", data, 0x3C)[0]
        if pe_off + 6 <= len(data) and data[pe_off : pe_off + 4] == b"PE\x00\x00":
            machine = struct.unpack_from("<H", data, pe_off + 4)[0]
            arch = {0x8664: "x86_64", 0xAA64: "arm64", 0x014C: "x86"}.get(machine, "unknown")
            return ("windows", arch)
        return ("windows", "unknown")

    # Linux ELF (\x7fELF -> ei_data -> e_machine)
    if data[:4] == b"\x7fELF":
        endian = "<" if data[5] == 1 else ">"
        e_machine = struct.unpack_from(f"{endian}H", data, 18)[0]
        arch = {62: "x86_64", 183: "arm64", 3: "x86"}.get(e_machine, "unknown")
        return ("linux", arch)

    # macOS Mach-O fat/universal binary (0xcafebabe)
    if data[:4] == b"\xca\xfe\xba\xbe":
        return ("macos", "universal_fat")

    # macOS thin Mach-O (magic -> cputype)
    if data[:4] in _MACHO_MAGICS:
        magic = data[:4]
        endian = "<" if magic in {b"\xce\xfa\xed\xfe", b"\xcf\xfa\xed\xfe"} else ">"
        cputype = struct.unpack_from(f"{endian}I", data, 4)[0]
        arch = {0x01000007: "x86_64", 0x0100000C: "arm64"}.get(cputype, "unknown")
        return ("macos", arch)

    return ("unknown", "unknown")


def detect_binary_os(path: Path) -> str:
    """Returns 'windows', 'linux', 'macos', or 'unknown' from executable headers."""
    return detect_binary_os_and_arch(path)[0]


def expected_os_and_arch_for_plat_tag(plat_tag: str) -> tuple[str, str]:
    p = plat_tag.lower()
    if p.startswith("win"):
        arch = "arm64" if "arm64" in p else ("x86_64" if ("amd64" in p or "x86_64" in p) else "unknown")
        return ("windows", arch)
    if "linux" in p or "manylinux" in p or "musllinux" in p:
        arch = "arm64" if ("aarch64" in p or "arm64" in p) else ("x86_64" if "x86_64" in p else "unknown")
        return ("linux", arch)
    if p.startswith("macosx") or "darwin" in p:
        arch = "arm64" if "arm64" in p else ("x86_64" if "x86_64" in p else "unknown")
        return ("macos", arch)
    return ("unknown", "unknown")


def validate_binaries_match_platform(plat_tag: str, bin_root: Path | None = None) -> list[Path]:
    """Raises RuntimeError if packaged binaries do not match ``plat_tag`` OS and arch."""
    bins = find_packaged_binaries(bin_root)
    if not bins:
        return bins
    if plat_tag == "any":
        raise RuntimeError(
            f"Refusing to build platform-independent 'any' wheel with native binaries: {bins}"
        )
    exp_os, exp_arch = expected_os_and_arch_for_plat_tag(plat_tag)
    for b in bins:
        actual_os, actual_arch = detect_binary_os_and_arch(b)
        if exp_os == "unknown" or actual_os != exp_os:
            raise RuntimeError(
                f"Binary/platform mismatch: wheel tag '{plat_tag}' expects '{exp_os}', "
                f"but '{b}' is '{actual_os}'."
            )
        if exp_arch != "unknown" and actual_arch != exp_arch:
            raise RuntimeError(
                f"Binary/architecture mismatch: wheel tag '{plat_tag}' expects '{exp_arch}', "
                f"but '{b}' is '{actual_arch}'."
            )
    return bins


cmdclass: dict[str, type] = {}
try:
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel

    class ModelVizBdistWheel(_bdist_wheel):  # type: ignore[misc,valid-type]
        def finalize_options(self) -> None:
            super().finalize_options()
            if find_packaged_binaries():
                self.root_is_pure = False

        def get_tag(self) -> tuple[str, str, str]:
            _python, _abi, plat = super().get_tag()
            bins = find_packaged_binaries()
            override = os.environ.get("MODELVIZ_PLAT_TAG", "").strip()
            if not bins:
                return ("py3", "none", override or "any")
            target_plat = (
                override
                or (getattr(self, "plat_name", None) or "").replace("-", "_").replace(".", "_")
                or sysconfig.get_platform().replace("-", "_").replace(".", "_")
                or plat
            )
            validate_binaries_match_platform(target_plat)
            return ("py3", "none", target_plat)

    cmdclass["bdist_wheel"] = ModelVizBdistWheel
except ImportError:
    pass

setup(cmdclass=cmdclass)
