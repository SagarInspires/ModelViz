"""Bundles the compiled Rust ``modelviz`` executable into
``python/modelviz/_bin/<os>-<arch>/<exe>`` for cross-platform wheels.
"""

from __future__ import annotations

import os
import platform
import shutil
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _host_tag() -> str:
    sys_name = platform.system().lower()
    mach = platform.machine().lower()
    os_tag = "windows" if sys_name.startswith("win") else ("macos" if sys_name == "darwin" else "linux")
    if mach in {"x86_64", "amd64", "x64"}:
        arch_tag = "x86_64"
    elif mach in {"aarch64", "arm64"}:
        arch_tag = "aarch64" if os_tag == "linux" else "arm64"
    else:
        arch_tag = mach
    return f"{os_tag}-{arch_tag}"


def main() -> int:
    tag = _host_tag()
    args = sys.argv[1:]
    if "--tag" in args:
        idx = args.index("--tag")
        tag = args[idx + 1]
        args = args[:idx] + args[idx + 2 :]

    exe = "modelviz.exe" if tag.startswith("windows-") else "modelviz"
    dest_dir = ROOT / "python" / "modelviz" / "_bin" / tag
    dest = dest_dir / exe

    if args:
        src = Path(args[0]).resolve()
    else:
        subprocess.run(
            ["cargo", "build", "--release", "-p", "modelviz-cli"],
            cwd=str(ROOT),
            check=True,
        )
        src = ROOT / "target" / "release" / exe

    if not src.is_file():
        print(f"error: compiled binary not found at {src}", file=sys.stderr)
        return 1

    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    if not tag.startswith("windows-"):
        dest.chmod(dest.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"Bundled {src} -> {dest} ({dest.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
