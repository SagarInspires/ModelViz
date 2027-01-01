"""Cross-platform bridge invoking the compiled Rust ``modelviz`` engine over JSON IR.

Binary resolution priority:
1. Explicit user override via ``MODELVIZ_BIN`` (fails loudly if invalid).
2. Platform-specific packaged binary: ``modelviz/_bin/<os>-<arch>/<exe>``.
3. Legacy flat packaged binary: ``modelviz/_bin/<exe>`` (only if OS-compatible).
4. Development workspace ``target/release`` or ``target/debug``.
5. System ``PATH`` lookup fallback.

Every candidate is validated for existence, OS magic bytes (PE / ELF / Mach-O),
and executable permission on Unix before execution.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .exceptions import BackendError

MAX_IR_BYTES = 32 * 1024 * 1024  # 32 MiB hard cap on JSON IR payloads
MAX_OUTPUT_BYTES = 64 * 1024 * 1024  # 64 MiB hard cap on rendered output
SUBPROCESS_TIMEOUT_SEC = 30.0

_MACHO_MAGICS = {
    b"\xfe\xed\xfa\xce",
    b"\xfe\xed\xfa\xcf",
    b"\xce\xfa\xed\xfe",
    b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _minimal_env() -> dict[str, str]:
    """Returns a minimal allowlisted environment so parent secrets are never leaked."""
    allow = (
        "PATH",
        "SYSTEMROOT",
        "WINDIR",
        "TEMP",
        "TMP",
        "HOME",
        "USERPROFILE",
        "LANG",
        "LC_ALL",
    )
    return {k: v for k in allow if (v := os.environ.get(k)) is not None}


def detect_platform_tag(
    system: str | None = None,
    machine: str | None = None,
) -> str:
    """Returns canonical platform tag like ``linux-x86_64`` or ``windows-x86_64``."""
    sys_name = (system if system is not None else platform.system()).lower()
    mach = (machine if machine is not None else platform.machine()).lower()

    if sys_name.startswith("win"):
        os_tag = "windows"
    elif sys_name == "darwin":
        os_tag = "macos"
    else:
        os_tag = "linux"

    if mach in {"x86_64", "amd64", "x64"}:
        arch_tag = "x86_64"
    elif mach in {"aarch64", "arm64"}:
        arch_tag = "aarch64" if os_tag == "linux" else "arm64"
    else:
        arch_tag = mach or "unknown"

    return f"{os_tag}-{arch_tag}"


def _exe_name(system: str | None = None) -> str:
    sys_name = (system if system is not None else platform.system()).lower()
    return "modelviz.exe" if sys_name.startswith("win") else "modelviz"


def _is_binary_compatible_with_os(path: Path, system: str | None = None) -> bool:
    """Checks executable magic bytes so a Windows PE binary is never run on Linux/macOS."""
    sys_name = (system if system is not None else platform.system()).lower()
    try:
        with path.open("rb") as fh:
            head = fh.read(4)
    except OSError:
        return False

    if sys_name.startswith("win"):
        return head[:2] == b"MZ"
    if sys_name == "darwin":
        return head in _MACHO_MAGICS
    return head == b"\x7fELF"


def _validate_candidate(path: Path, source: str, system: str | None = None) -> str | None:
    """Returns ``None`` if candidate is valid, else a human-readable rejection reason."""
    if not path.is_file():
        return f"{source} binary does not exist: {path}"
    if not _is_binary_compatible_with_os(path, system=system):
        return f"{source} binary is incompatible with host OS: {path}"
    sys_name = (system if system is not None else platform.system()).lower()
    if not sys_name.startswith("win") and not os.access(path, os.X_OK):
        return f"{source} binary is not executable (missing +x): {path}"
    return None


def resolve_rust_binary(
    *,
    system: str | None = None,
    machine: str | None = None,
) -> tuple[Path, str]:
    """Returns ``(binary_path, source)`` for the first valid compatible Rust backend."""
    exe_name = _exe_name(system=system)
    tag = detect_platform_tag(system=system, machine=machine)

    # 1. Explicit user override (always fails loudly when invalid)
    env_bin = os.environ.get("MODELVIZ_BIN")
    if env_bin:
        p = Path(env_bin)
        reason = _validate_candidate(p, "env:MODELVIZ_BIN", system=system)
        if reason is not None:
            raise BackendError(reason)
        return (p, "env:MODELVIZ_BIN")

    # 2. Platform-specific packaged executable inside modelviz/_bin/<tag>/
    bin_root = Path(__file__).resolve().parent / "_bin"
    candidates: list[tuple[Path, str]] = [
        (bin_root / tag / exe_name, f"packaged:{tag}"),
        (bin_root / exe_name, "packaged:legacy"),
    ]

    # 3. Development workspace builds
    root = _repo_root()
    for profile in ("release", "debug"):
        candidates.append((root / "target" / profile / exe_name, f"workspace:{profile}"))

    # 4. PATH fallback
    which = shutil.which(exe_name) or shutil.which("modelviz")
    if which:
        candidates.append((Path(which), "path"))

    rejected: list[str] = []
    for path, source in candidates:
        reason = _validate_candidate(path, source, system=system)
        if reason is None:
            return (path, source)
        if path.exists():
            rejected.append(reason)

    details = f" Rejected candidates: {'; '.join(rejected)}." if rejected else ""
    raise BackendError(
        f"Could not locate a compatible Rust `modelviz` binary for platform '{tag}'.{details} "
        "Install a platform wheel from GitHub Releases, build locally with "
        "`cargo build --release -p modelviz-cli`, or set MODELVIZ_BIN to a valid executable."
    )


def find_rust_binary() -> Path:
    """Locates the compiled Rust ``modelviz`` CLI binary."""
    path, _source = resolve_rust_binary()
    return path


def rust_backend_info() -> dict[str, Any]:
    """Returns diagnostic metadata about the Rust backend without raising."""
    tag = detect_platform_tag()
    try:
        path, source = resolve_rust_binary()
        proc = subprocess.run(
            [str(path), "--help"],
            text=True,
            encoding="utf-8",
            capture_output=True,
            check=False,
            timeout=10.0,
            env=_minimal_env(),
        )
        lines = (proc.stderr or proc.stdout).splitlines()
        first_line = lines[0].strip() if lines else "available"
        return {
            "available": True,
            "compatible": True,
            "platform_tag": tag,
            "path": str(path),
            "source": source,
            "banner": first_line,
        }
    except Exception as exc:
        return {
            "available": False,
            "compatible": False,
            "platform_tag": tag,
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
        try:
            proc = subprocess.run(
                [str(binary), "compare-ir", str(path_a), str(path_b), "--style", style],
                text=True,
                encoding="utf-8",
                capture_output=True,
                check=False,
                timeout=SUBPROCESS_TIMEOUT_SEC,
                env=_minimal_env(),
            )
        except subprocess.TimeoutExpired as exc:
            raise BackendError(
                f"Rust compare-ir timed out after {SUBPROCESS_TIMEOUT_SEC:.0f}s"
            ) from exc
    if proc.returncode != 0:
        raise BackendError(
            f"Rust compare-ir failed (exit {proc.returncode}): {proc.stderr.strip()}"
        )
    return proc.stdout
