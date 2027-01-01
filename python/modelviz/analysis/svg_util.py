"""Shared pure-SVG colormaps, XML escaping, and theme tokens for analysis figures."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AnalysisTheme:
    style: str
    bg: str
    surface: str
    text: str
    muted: str
    border: str
    accent: str
    accent_alt: str


THEMES: dict[str, AnalysisTheme] = {
    "modern": AnalysisTheme(
        style="modern",
        bg="#0B1120",
        surface="#172033",
        text="#F1F5F9",
        muted="#94A3B8",
        border="#334155",
        accent="#38BDF8",
        accent_alt="#C084FC",
    ),
    "scientific": AnalysisTheme(
        style="scientific",
        bg="#FFFFFF",
        surface="#F8FAFC",
        text="#0F172A",
        muted="#475569",
        border="#CBD5E1",
        accent="#2563EB",
        accent_alt="#7C3AED",
    ),
    "technical": AnalysisTheme(
        style="technical",
        bg="#F4F7FB",
        surface="#FFFFFF",
        text="#0B192C",
        muted="#334E68",
        border="#9FB3C8",
        accent="#0284C7",
        accent_alt="#059669",
    ),
}


def get_theme(style: str) -> AnalysisTheme:
    return THEMES.get(style.lower(), THEMES["modern"])


def xml_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


def viridis_hex(value: float) -> str:
    """Maps normalized ``value`` in ``[0, 1]`` to an approximate Viridis hex color."""
    v = max(0.0, min(1.0, value))
    stops = [
        (0.00, (68, 1, 84)),
        (0.25, (59, 82, 139)),
        (0.50, (33, 145, 140)),
        (0.75, (94, 201, 98)),
        (1.00, (253, 231, 37)),
    ]
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t0 <= v <= t1:
            f = (v - t0) / max(t1 - t0, 1e-9)
            r = int(round(c0[0] + (c1[0] - c0[0]) * f))
            g = int(round(c0[1] + (c1[1] - c0[1]) * f))
            b = int(round(c0[2] + (c1[2] - c0[2]) * f))
            return f"#{r:02x}{g:02x}{b:02x}"
    return "#fde725"


def plasma_hex(value: float) -> str:
    """Maps normalized ``value`` in ``[0, 1]`` to an approximate Magma/Plasma hex color."""
    v = max(0.0, min(1.0, value))
    stops = [
        (0.00, (13, 8, 135)),
        (0.33, (156, 23, 158)),
        (0.66, (237, 121, 83)),
        (1.00, (240, 249, 33)),
    ]
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t0 <= v <= t1:
            f = (v - t0) / max(t1 - t0, 1e-9)
            r = int(round(c0[0] + (c1[0] - c0[0]) * f))
            g = int(round(c0[1] + (c1[1] - c0[1]) * f))
            b = int(round(c0[2] + (c1[2] - c0[2]) * f))
            return f"#{r:02x}{g:02x}{b:02x}"
    return "#f0f921"


def render_matrix_svg(
    matrix: list[list[float]],
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    cmap: str = "viridis",
) -> str:
    """Renders a 2D numeric matrix as crisp vector rects inside ``(x, y, width, height)``."""
    rows = len(matrix)
    if rows == 0 or not matrix[0]:
        return ""
    cols = len(matrix[0])
    flat = [v for row in matrix for v in row]
    lo, hi = min(flat), max(flat)
    span = hi - lo
    cw = width / cols
    ch = height / rows
    color_fn = plasma_hex if cmap == "plasma" else viridis_hex

    parts: list[str] = []
    for r, row in enumerate(matrix):
        ry = y + r * ch
        for c, val in enumerate(row):
            norm = (val - lo) / span if span > 1e-12 else 0.0
            rx = x + c * cw
            parts.append(
                f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{cw + 0.35:.2f}" height="{ch + 0.35:.2f}" fill="{color_fn(norm)}"/>'
            )
    return "".join(parts)


def render_colorbar_svg(
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    lo: float = 0.0,
    hi: float = 1.0,
    cmap: str = "viridis",
    label: str = "",
    theme: AnalysisTheme | None = None,
    steps: int = 24,
) -> str:
    """Renders a horizontal publication-grade vector colorbar with tick labels."""
    th = theme or THEMES["modern"]
    color_fn = plasma_hex if cmap == "plasma" else viridis_hex
    sw = width / max(steps, 1)
    parts = [
        f'<rect x="{x + i * sw:.1f}" y="{y:.1f}" width="{sw + 0.4:.2f}" height="{height:.1f}" fill="{color_fn(i / max(steps - 1, 1))}"/>'
        for i in range(steps)
    ]
    parts.append(
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height:.1f}" fill="none" stroke="{th.border}" stroke-width="0.9"/>'
    )
    mid = 0.5 * (lo + hi)
    parts.append(
        f'<text x="{x:.1f}" y="{y + height + 11:.1f}" font-family="ui-monospace,Consolas,monospace" font-size="8.5" fill="{th.muted}">{lo:.2f}</text>'
    )
    parts.append(
        f'<text x="{x + width * 0.5:.1f}" y="{y + height + 11:.1f}" text-anchor="middle" font-family="ui-monospace,Consolas,monospace" font-size="8.5" fill="{th.muted}">{mid:.2f}</text>'
    )
    parts.append(
        f'<text x="{x + width:.1f}" y="{y + height + 11:.1f}" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="8.5" fill="{th.muted}">{hi:.2f}</text>'
    )
    if label:
        parts.append(
            f'<text x="{x - 8:.1f}" y="{y + height - 1:.1f}" text-anchor="end" font-family="system-ui,sans-serif" font-size="9" font-weight="600" fill="{th.muted}">{xml_escape(label)}</text>'
        )
    return "".join(parts)
