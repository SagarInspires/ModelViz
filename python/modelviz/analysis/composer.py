"""Publication-grade multi-panel SVG figure composition engine."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .svg_util import get_theme, xml_escape


@dataclass(frozen=True)
class FigurePanel:
    """Single labeled panel placed inside a composed publication plate."""

    label: str  # e.g. "A", "B", "C"
    title: str
    svg: str
    caption: str = ""


_VIEWBOX_RE = re.compile(r'viewBox="0 0 ([0-9.]+) ([0-9.]+)"')


def _extract_size(svg: str) -> tuple[float, float]:
    m = _VIEWBOX_RE.search(svg)
    if m:
        return (float(m.group(1)), float(m.group(2)))
    return (800.0, 400.0)


def _strip_outer_svg(svg: str) -> str:
    start = svg.find(">")
    end = svg.rfind("</svg>")
    if start == -1 or end == -1 or end <= start:
        return svg
    return svg[start + 1 : end]


class FigureComposer:
    """Composes multiple ModelViz SVGs into one numbered, publication-ready plate."""

    def __init__(
        self,
        title: str,
        subtitle: str = "",
        *,
        style: str = "scientific",
        plate_width: float = 1280.0,
    ) -> None:
        self.title = title
        self.subtitle = subtitle
        self.style = style
        self.plate_width = plate_width
        self.panels: list[FigurePanel] = []

    def add_panel(self, label: str, title: str, svg: str, caption: str = "") -> None:
        self.panels.append(FigurePanel(label=label, title=title, svg=svg, caption=caption))

    def render(self) -> str:
        th = get_theme(self.style)
        margin = 28.0
        header_h = 84.0
        panel_pad = 16.0
        panel_hdr_h = 30.0
        gap = 20.0
        inner_w = self.plate_width - 2.0 * margin - 2.0 * panel_pad

        cursor_y = header_h + 24.0
        rendered_panels: list[str] = []

        for panel in self.panels:
            orig_w, orig_h = _extract_size(panel.svg)
            scale = min(1.0, inner_w / max(orig_w, 1.0))
            draw_w = orig_w * scale
            draw_h = orig_h * scale
            caption_h = 22.0 if panel.caption else 0.0
            box_h = panel_hdr_h + draw_h + caption_h + panel_pad

            bx = margin
            by = cursor_y
            bw = self.plate_width - 2.0 * margin
            tx = bx + (bw - draw_w) * 0.5
            ty = by + panel_hdr_h

            rendered_panels.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{box_h:.1f}" rx="8" '
                f'fill="{th.surface}" stroke="{th.border}" stroke-width="1.2"/>'
                f'<text x="{bx + 14:.1f}" y="{by + 20:.1f}" font-family="system-ui,sans-serif" font-size="13" font-weight="800" fill="{th.accent}">{xml_escape(panel.label)}</text>'
                f'<text x="{bx + 32:.1f}" y="{by + 20:.1f}" font-family="system-ui,sans-serif" font-size="12.5" font-weight="700" fill="{th.text}">{xml_escape(panel.title)}</text>'
                f'<g transform="translate({tx:.1f}, {ty:.1f}) scale({scale:.4f})">{_strip_outer_svg(panel.svg)}</g>'
            )
            if panel.caption:
                rendered_panels.append(
                    f'<text x="{bx + 14:.1f}" y="{ty + draw_h + 15:.1f}" font-family="Georgia,serif" font-size="10.5" font-style="italic" fill="{th.muted}">{xml_escape(panel.caption)}</text>'
                )
            cursor_y += box_h + gap

        total_h = cursor_y + 12.0
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.plate_width:.0f}" height="{total_h:.0f}" viewBox="0 0 {self.plate_width:.0f} {total_h:.0f}">',
            f'<rect width="{self.plate_width:.0f}" height="{total_h:.0f}" fill="{th.bg}"/>',
            f'<rect width="{self.plate_width:.0f}" height="{header_h:.0f}" fill="{th.surface}"/>',
            f'<line x1="0" y1="{header_h:.0f}" x2="{self.plate_width:.0f}" y2="{header_h:.0f}" stroke="{th.border}"/>',
            f'<text x="{margin:.0f}" y="38" font-family="Georgia,serif" font-size="24" font-weight="700" fill="{th.text}">{xml_escape(self.title)}</text>',
            f'<text x="{margin:.0f}" y="62" font-family="system-ui,sans-serif" font-size="12.5" fill="{th.muted}">{xml_escape(self.subtitle)}</text>',
            *rendered_panels,
            "</svg>\n",
        ]
        return "".join(parts)
