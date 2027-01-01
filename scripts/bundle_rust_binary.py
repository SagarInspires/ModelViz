"""Bundles the compiled Rust ``modelviz`` executable into ``python/modelviz/_bin/``
so platform-specific wheels work without requiring Rust on the user's machine.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    exe = "modelviz.exe" if os.name == "nt" else "modelviz"
    dest_dir = ROOT / "python" / "modelviz" / "_bin"
    dest = dest_dir / exe

    # Allow passing a prebuilt binary path directly
    if len(sys.argv) >= 2:
        src = Path(sys.argv[1]).resolve()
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
    if os.name != "nt":
        dest.chmod(dest.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"Bundled {src} -> {dest} ({dest.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
