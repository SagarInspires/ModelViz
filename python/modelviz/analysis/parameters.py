"""Publication-grade layer-wise parameter distribution SVG figure with exact reconciliation."""

from __future__ import annotations

from ..ir import ModelIR
from .svg_util import get_theme, xml_escape


def render_parameter_analysis_svg(
    ir: ModelIR,
    *,
    style: str = "modern",
    max_bars: int = 14,
) -> str:
    """Renders a horizontal bar chart of layer-wise parameter counts that ALWAYS
    reconciles with the full model total (including any remaining layers beyond ``max_bars``).
    """
    th = get_theme(style)
    all_rows = [
        (n.name, n.params.total, n.params.trainable)
        for n in ir.nodes
        if n.params.total > 0 and not n.params.shared
    ]
    all_rows.sort(key=lambda r: r[1], reverse=True)

    if not all_rows:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="150" viewBox="0 0 760 150">'
            f'<rect width="760" height="150" fill="{th.bg}"/>'
            f'<text x="28" y="54" font-family="system-ui,sans-serif" font-size="18" font-weight="700" fill="{th.text}">'
            f'{xml_escape(ir.name)} — Parameter Analysis</text>'
            f'<text x="28" y="92" font-family="system-ui,sans-serif" font-size="13" fill="{th.muted}">'
            f'No learnable parameters recorded for this model.</text></svg>\n'
        )

    model_total = sum(r[1] for r in all_rows)
    model_trainable = sum(r[2] for r in all_rows)
    model_frozen = model_total - model_trainable

    shown = list(all_rows[:max_bars])
    remaining = all_rows[max_bars:]
    if remaining:
        rem_total = sum(r[1] for r in remaining)
        rem_trainable = sum(r[2] for r in remaining)
        shown.append((f"Other ({len(remaining)} layers)", rem_total, rem_trainable))

    max_p = max(r[1] for r in shown)
    header_h = 78.0
    row_h = 30.0
    width = 900.0
    height = header_h + len(shown) * row_h + 44.0
    bar_x = 260.0
    max_bar_w = 440.0

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" viewBox="0 0 {width:.0f} {height:.0f}">',
        f'<rect width="{width:.0f}" height="{height:.0f}" fill="{th.bg}"/>',
        f'<rect width="{width:.0f}" height="{header_h:.0f}" fill="{th.surface}"/>',
        f'<line x1="0" y1="{header_h:.0f}" x2="{width:.0f}" y2="{header_h:.0f}" stroke="{th.border}"/>',
        f'<text x="28" y="32" font-family="system-ui,sans-serif" font-size="19" font-weight="700" fill="{th.text}">'
        f'{xml_escape(ir.name)} — Parameter Distribution</text>',
        f'<text x="28" y="54" font-family="system-ui,sans-serif" font-size="11.5" fill="{th.muted}">'
        f'Total: {model_total:,} params ({model_trainable:,} trainable · {model_frozen:,} frozen) '
        f'across {len(all_rows)} parameterized layers · reconciled 100%</text>',
    ]

    cum = 0
    for i, (name, total, trainable) in enumerate(shown):
        y = header_h + 18.0 + i * row_h
        cum += total
        bw = (total / max(max_p, 1)) * max_bar_w
        tw = (trainable / max(max_p, 1)) * max_bar_w
        share = 100.0 * total / max(model_total, 1)
        cum_pct = 100.0 * cum / max(model_total, 1)

        short = name if len(name) <= 30 else name[:29] + "…"
        parts.append(
            f'<text x="28" y="{y + 14:.1f}" font-family="ui-monospace,Consolas,monospace" font-size="10.5" fill="{th.text}">{xml_escape(short)}</text>'
        )
        parts.append(
            f'<rect x="{bar_x:.1f}" y="{y + 2:.1f}" width="{bw:.1f}" height="17" rx="3" fill="{th.accent_alt}" fill-opacity="0.35"/>'
        )
        parts.append(
            f'<rect x="{bar_x:.1f}" y="{y + 2:.1f}" width="{tw:.1f}" height="17" rx="3" fill="{th.accent}"/>'
        )
        parts.append(
            f'<text x="{bar_x + bw + 8:.1f}" y="{y + 14:.1f}" font-family="ui-monospace,Consolas,monospace" font-size="10" fill="{th.muted}">'
            f'{total:,} ({share:.1f}% · cum {cum_pct:.0f}%)</text>'
        )

    parts.append("</svg>\n")
    return "".join(parts)
