"""Command-line entry point for ``python -m modelviz`` (diagnostics & version)."""

from __future__ import annotations

import importlib
import json
import os
import platform
import sys
import tempfile
from pathlib import Path
from typing import Any

from .backend import rust_backend_info

__all__ = ["collect_doctor_report", "main"]


def _probe_optional(module_name: str) -> dict[str, Any]:
    try:
        mod = importlib.import_module(module_name)
        return {
            "installed": True,
            "version": getattr(mod, "__version__", "installed"),
        }
    except Exception:
        return {"installed": False, "version": None}


def _check_writable_cwd() -> bool:
    try:
        with tempfile.TemporaryFile(dir=Path.cwd()):
            return True
    except OSError:
        return False


def collect_doctor_report() -> dict[str, Any]:
    """Collects non-fatal environment & backend diagnostics."""
    from . import __version__

    backend = rust_backend_info()
    frameworks = {
        "pytorch": _probe_optional("torch"),
        "sklearn": _probe_optional("sklearn"),
        "onnx": _probe_optional("onnx"),
    }
    adapters = [name for name, info in frameworks.items() if info["installed"]]
    return {
        "modelviz_version": __version__,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "os_name": os.name,
        "rust_backend": backend,
        "optional_frameworks": frameworks,
        "ready_adapters": adapters,
        "render_formats": ["svg", "html", "json"],
        "cwd_writable": _check_writable_cwd(),
    }


def _format_doctor(report: dict[str, Any]) -> str:
    rb = report["rust_backend"]
    lines = [
        f"ModelViz Doctor — v{report['modelviz_version']}",
        f"  Python          : {report['python_version']}",
        f"  Platform        : {report['platform']} ({report['machine']})",
        f"  Rust backend    : {'OK' if rb['available'] else 'MISSING'}",
    ]
    if rb["available"]:
        lines.append(f"    Path          : {rb['path']} ({rb['source']})")
        lines.append(f"    Banner        : {rb['banner']}")
    else:
        lines.append(f"    Error         : {rb.get('error', 'unknown')}")

    lines.append("  Optional frameworks:")
    for name, info in report["optional_frameworks"].items():
        status = info["version"] if info["installed"] else "not installed"
        lines.append(f"    - {name:<10}: {status}")
    lines.append(f"  Render formats  : {', '.join(report['render_formats'])}")
    lines.append(f"  CWD writable    : {'yes' if report['cwd_writable'] else 'no'}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from . import __version__

    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args[0] if args else "help"

    if cmd in {"--version", "-V", "version"}:
        print(f"modelviz {__version__}")
        return 0

    if cmd == "doctor":
        report = collect_doctor_report()
        if "--json" in args:
            print(json.dumps(report, indent=2))
        else:
            print(_format_doctor(report))
        return 0 if report["rust_backend"]["available"] else 1

    print(
        "Usage: python -m modelviz <command>\n"
        "\n"
        "Commands:\n"
        "  doctor [--json]   Check Python, Rust backend, and optional adapters\n"
        "  --version         Print installed ModelViz version"
    )
    return 0
