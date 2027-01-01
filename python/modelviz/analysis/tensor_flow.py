"""Tensor-flow shape progression SVG showing spatial and channel transformations."""

from __future__ import annotations

import math

from ..ir import ModelIR
from .activations import ActivationRecord
from .svg_util import get_theme, xml_escape


def render_tensor_flow_svg(
    ir: ModelIR,
    activations: list[ActivationRecord] | None = None,
    *,
    style: str = "modern",
) -> str:
    """Renders a proportional tensor-flow strip distinguishing runtime vs static shapes."""
    th = get_theme(style)
    items: list[tuple[str, tuple[int | str, ...], str]] = []

    if activations:
        for rec in activations:
            items.append((rec.layer_name, rec.shape, "runtime"))
    else:
        for node in ir.nodes:
            if node.outputs:
                items.append((node.name, node.outputs[0].shape, "static"))

    if not items:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="150" viewBox="0 0 760 150">'
            f'<rect width="760" height="150" fill="{th.bg}"/>'
            f'<text x="28" y="54" font-family="system-ui,sans-serif" font-size="18" font-weight="700" fill="{th.text}">'
            f'{xml_escape(ir.name)} — Tensor Flow</text>'
            f'<text x="28" y="92" font-family="system-ui,sans-serif" font-size="13" fill="{th.muted}">'
            f'No tensor shape metadata available (supply input_data to capture runtime shapes).</text></svg>\n'
        )

    bar_w = 88.0
    gap = 26.0
    header_h = 74.0
    base_y = 248.0
    width = max(780.0, 56.0 + len(items) * (bar_w + gap))
    height = 316.0

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" viewBox="0 0 {width:.0f} {height:.0f}">',
        f'<rect width="{width:.0f}" height="{height:.0f}" fill="{th.bg}"/>',
        f'<rect width="{width:.0f}" height="{header_h:.0f}" fill="{th.surface}"/>',
        f'<line x1="0" y1="{header_h:.0f}" x2="{width:.0f}" y2="{header_h:.0f}" stroke="{th.border}"/>',
        f'<text x="28" y="34" font-family="system-ui,sans-serif" font-size="19" font-weight="700" fill="{th.text}">'
        f'{xml_escape(ir.name)} — Tensor Flow &amp; Dimensionality</text>',
        f'<text x="28" y="55" font-family="system-ui,sans-serif" font-size="11.5" fill="{th.muted}">'
        f'Bar height reflects log₂(elements) · Source: {items[0][2]} shapes</text>',
    ]

    x = 28.0
    for idx, (label, shape, src) in enumerate(items):
        elems = 1
        for d in shape:
            if isinstance(d, int) and d > 0:
                elems *= d
        bh = max(24.0, min(140.0, math.log2(max(elems, 2)) * 7.8))
        by = base_y - bh
        color = th.accent if src == "runtime" else th.accent_alt
        parts.append(
            f'<rect x="{x:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="6" fill="{color}" fill-opacity="0.22" stroke="{color}" stroke-width="1.6"/>'
        )
        shape_s = "[" + ",".join(str(d) for d in shape) + "]"
        parts.append(
            f'<text x="{x + bar_w * 0.5:.1f}" y="{by - 8:.1f}" text-anchor="middle" font-family="ui-monospace,Consolas,monospace" font-size="9.5" fill="{th.text}">{xml_escape(shape_s)}</text>'
        )
        short = label if len(label) <= 13 else label[:12] + "…"
        parts.append(
            f'<text x="{x + bar_w * 0.5:.1f}" y="{base_y + 18:.1f}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="10.5" font-weight="600" fill="{th.text}">{xml_escape(short)}</text>'
        )
        parts.append(
            f'<text x="{x + bar_w * 0.5:.1f}" y="{base_y + 34:.1f}" text-anchor="middle" font-family="ui-monospace,Consolas,monospace" font-size="9" fill="{th.muted}">{src}</text>'
        )
        if idx + 1 < len(items):
            parts.append(
                f'<line x1="{x + bar_w + 3:.1f}" y1="{base_y - 44:.1f}" x2="{x + bar_w + gap - 3:.1f}" y2="{base_y - 44:.1f}" stroke="{th.muted}" stroke-width="1.4"/>'
            )
        x += bar_w + gap

    parts.append("</svg>\n")
    return "".join(parts)
