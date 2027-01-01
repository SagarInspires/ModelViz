"""Bridge invoking the compiled Rust ``modelviz`` engine over canonical JSON IR.

Binary resolution order:
1. Packaged Rust executable inside ``modelviz/_bin/`` (wheel installs).
2. Explicit user override via ``MODELVIZ_BIN`` environment variable.
3. Development workspace ``target/release`` or ``target/debug``.
4. System ``PATH`` lookup fallback.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .exceptions import BackendError

MAX_IR_BYTES = 32 * 1024 * 1024  # 32 MiB hard cap on JSON IR payloads
MAX_OUTPUT_BYTES = 64 * 1024 * 1024  # 64 MiB hard cap on rendered output
SUBPROCESS_TIMEOUT_SEC = 30.0


def _minimal_env() -> dict[str, str]:
    """Returns a minimal allowlisted environment so parent secrets are never leaked."""
    allow = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "HOME", "USERPROFILE", "LANG", "LC_ALL")
    return {k: v for k in allow if (v := os.environ.get(k)) is not None}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _exe_name() -> str:
    return "modelviz.exe" if os.name == "nt" else "modelviz"


def resolve_rust_binary() -> tuple[Path, str]:
    """Returns ``(binary_path, source)`` where ``source`` describes where it was found."""
    exe_name = _exe_name()

    # 1. Explicit user override (always respected when set)
    env_bin = os.environ.get("MODELVIZ_BIN")
    if env_bin:
        p = Path(env_bin)
        if p.is_file():
            return (p, "env:MODELVIZ_BIN")
        raise BackendError(f"MODELVIZ_BIN points to missing file: {p}")

    # 2. Packaged executable inside wheel
    pkg_bin = Path(__file__).resolve().parent / "_bin" / exe_name
    if pkg_bin.is_file():
        return (pkg_bin, "packaged")

    # 3. Development workspace builds
    root = _repo_root()
    for profile in ("release", "debug"):
        cand = root / "target" / profile / exe_name
        if cand.is_file():
            return (cand, f"workspace:{profile}")

    # 4. PATH fallback
    which = shutil.which(exe_name) or shutil.which("modelviz")
    if which:
        return (Path(which), "path")

    raise BackendError(
        "Could not locate compiled Rust `modelviz` binary. "
        "Install a prebuilt wheel, build with `cargo build --release -p modelviz-cli`, "
        "or set MODELVIZ_BIN to the executable path."
    )


def find_rust_binary() -> Path:
    """Locates the compiled Rust ``modelviz`` CLI binary."""
    path, _source = resolve_rust_binary()
    return path


def rust_backend_info() -> dict[str, Any]:
    """Returns diagnostic metadata about the Rust backend without raising."""
    try:
        path, source = resolve_rust_binary()
        proc = subprocess.run(
            [str(path), "--help"],
            text=True,
            encoding="utf-8",
            capture_output=True,
            check=False,
        )
        first_line = (proc.stderr or proc.stdout).splitlines()[0] if (proc.stderr or proc.stdout) else "available"
        return {
            "available": True,
            "path": str(path),
            "source": source,
            "banner": first_line.strip(),
        }
    except Exception as exc:
        return {
            "available": False,
            "path": None,
            "source": None,
            "error": str(exc),
        }


def render_ir_via_rust(
    ir_dict: dict[str, Any],
    *,
    style: str = "modern",
    fmt: str = "svg",
    show_shapes: bool = True,
    show_params: bool = True,
    show_legend: bool = True,
    show_header: bool = True,
) -> str:
    """Renders a ModelIR dictionary via the Rust engine and returns SVG/HTML/JSON."""
    binary = find_rust_binary()
    payload = json.dumps(ir_dict, ensure_ascii=False)
    if len(payload.encode("utf-8")) > MAX_IR_BYTES:
        raise BackendError(f"IR payload exceeds maximum allowed size ({MAX_IR_BYTES} bytes)")
    cmd = [
        str(binary),
        "render-ir",
        "-",
        "--style",
        style,
        "--format",
        fmt,
        "--show-shapes",
        "true" if show_shapes else "false",
        "--show-params",
        "true" if show_params else "false",
        "--show-legend",
        "true" if show_legend else "false",
        "--show-header",
        "true" if show_header else "false",
    ]
    try:
        proc = subprocess.run(
            cmd,
            input=payload,
            text=True,
            encoding="utf-8",
            capture_output=True,
            check=False,
            timeout=SUBPROCESS_TIMEOUT_SEC,
            env=_minimal_env(),
        )
    except subprocess.TimeoutExpired as exc:
        raise BackendError(
            f"Rust render-ir timed out after {SUBPROCESS_TIMEOUT_SEC:.0f}s"
        ) from exc
    if proc.returncode != 0:
        raise BackendError(
            f"Rust render-ir failed (exit {proc.returncode}): {proc.stderr.strip()}"
        )
    if len(proc.stdout.encode("utf-8")) > MAX_OUTPUT_BYTES:
        raise BackendError(
            f"Rendered output exceeds maximum allowed size ({MAX_OUTPUT_BYTES} bytes)"
        )
    return proc.stdout


def validate_ir_via_rust(ir_dict: dict[str, Any]) -> dict[str, Any]:
    """Validates a ModelIR dictionary using the Rust validator and returns parsed JSON."""
    binary = find_rust_binary()
    payload = json.dumps(ir_dict, ensure_ascii=False)
    try:
        proc = subprocess.run(
            [str(binary), "validate-ir", "-"],
            input=payload,
            text=True,
            encoding="utf-8",
            capture_output=True,
            check=False,
            timeout=SUBPROCESS_TIMEOUT_SEC,
            env=_minimal_env(),
        )
    except subprocess.TimeoutExpired as exc:
        raise BackendError(
            f"Rust validate-ir timed out after {SUBPROCESS_TIMEOUT_SEC:.0f}s"
        ) from exc
    if proc.stdout.strip():
        return json.loads(proc.stdout)
    raise BackendError(
        f"Rust validate-ir failed (exit {proc.returncode}): {proc.stderr.strip()}"
    )


def compare_ir_via_rust(
    ir_a: dict[str, Any],
    ir_b: dict[str, Any],
    *,
    style: str = "modern",
) -> str:
    """Generates a side-by-side comparison SVG using the Rust renderer."""
    binary = find_rust_binary()
    with tempfile.TemporaryDirectory(prefix="modelviz_") as tmp:
        path_a = Path(tmp) / "a.json"
        path_b = Path(tmp) / "b.json"
        path_a.write_text(json.dumps(ir_a, ensure_ascii=False), encoding="utf-8")
        path_b.write_text(json.dumps(ir_b, ensure_ascii=False), encoding="utf-8")
        proc = subprocess.run(
            [str(binary), "compare-ir", str(path_a), str(path_b), "--style", style],
            text=True,
            encoding="utf-8",
            capture_output=True,
            check=False,
        )
    if proc.returncode != 0:
        raise BackendError(
            f"Rust compare-ir failed (exit {proc.returncode}): {proc.stderr.strip()}"
        )
    return proc.stdout
