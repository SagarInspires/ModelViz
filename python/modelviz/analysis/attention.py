"""Real Transformer multi-head attention capture, entropy stats, and heatmap SVG."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .svg_util import get_theme, render_matrix_svg, xml_escape


@dataclass(frozen=True)
class AttentionRecord:
    """Real multi-head attention weights captured from ``nn.MultiheadAttention``."""

    layer_name: str
    num_heads: int
    seq_len: int
    head_entropies: list[float]
    matrices: list[list[list[float]]]  # [head][q][k]


def _entropy_rows(mat: list[list[float]]) -> float:
    eps = 1e-9
    total = 0.0
    for row in mat:
        h = 0.0
        for p in row:
            pv = max(p, 0.0)
            if pv > eps:
                h -= pv * math.log(pv)
        total += h
    return total / max(len(mat), 1)


def capture_attention(
    model: Any,
    input_data: Any,
    *,
    max_layers: int = 4,
    max_heads: int = 4,
    max_seq: int = 24,
) -> list[AttentionRecord]:
    """Captures actual per-head attention weights by temporarily enabling
    ``need_weights=True, average_attn_weights=False`` on ``nn.MultiheadAttention``.

    Never fabricates attention maps when none are returned.
    """
    import torch
    import torch.nn as nn

    records: list[AttentionRecord] = []
    patches: list[tuple[Any, Any]] = []

    for name, mod in model.named_modules():
        if isinstance(mod, nn.MultiheadAttention):
            orig_forward = mod.forward

            def make_wrapped(orig: Any, lname: str):
                def wrapped(*args: Any, **kwargs: Any) -> Any:
                    kwargs["need_weights"] = True
                    kwargs["average_attn_weights"] = False
                    res = orig(*args, **kwargs)
                    if (
                        len(records) < max_layers
                        and isinstance(res, tuple)
                        and len(res) >= 2
                        and torch.is_tensor(res[1])
                    ):
                        w = res[1].detach().float().cpu()
                        if w.ndim == 4:
                            heads_total = int(w.shape[1])
                            seq_total = int(w.shape[2])
                            h_show = min(heads_total, max_heads)
                            s_show = min(seq_total, max_seq)
                            mats: list[list[list[float]]] = []
                            ents: list[float] = []
                            for hi in range(h_show):
                                m = [
                                    [float(v) for v in row]
                                    for row in w[0, hi, :s_show, :s_show].tolist()
                                ]
                                mats.append(m)
                                ents.append(round(_entropy_rows(m), 3))
                            records.append(
                                AttentionRecord(
                                    layer_name=lname,
                                    num_heads=heads_total,
                                    seq_len=seq_total,
                                    head_entropies=ents,
                                    matrices=mats,
                                )
                            )
                    return res

                return wrapped

            patches.append((mod, orig_forward))
            mod.forward = make_wrapped(orig_forward, name)

    was_training = bool(model.training)
    try:
        model.eval()
        with torch.no_grad():
            model(input_data)
    finally:
        for mod, orig in patches:
            mod.forward = orig
        model.train(was_training)

    return records


def render_attention_svg(
    model_name: str,
    records: list[AttentionRecord],
    *,
    style: str = "modern",
) -> str:
    """Renders real multi-head attention heatmaps with per-head Shannon entropy."""
    th = get_theme(style)
    if not records:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="160" viewBox="0 0 760 160">'
            f'<rect width="760" height="160" fill="{th.bg}"/>'
            f'<text x="32" y="56" font-family="system-ui,sans-serif" font-size="18" font-weight="700" fill="{th.text}">'
            f'{xml_escape(model_name)} — Attention Weights</text>'
            f'<text x="32" y="96" font-family="system-ui,sans-serif" font-size="13" fill="{th.muted}">'
            f'No nn.MultiheadAttention weights captured (no fabricated matrices generated).</text></svg>\n'
        )

    tile = 132.0
    gap = 18.0
    header_h = 74.0
    row_h = 196.0
    max_heads = max(len(r.matrices) for r in records)
    width = max(780.0, 56.0 + max_heads * (tile + gap))
    height = header_h + len(records) * row_h + 24.0

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" viewBox="0 0 {width:.0f} {height:.0f}">',
        f'<rect width="{width:.0f}" height="{height:.0f}" fill="{th.bg}"/>',
        f'<rect width="{width:.0f}" height="{header_h:.0f}" fill="{th.surface}"/>',
        f'<line x1="0" y1="{header_h:.0f}" x2="{width:.0f}" y2="{header_h:.0f}" stroke="{th.border}"/>',
        f'<text x="28" y="34" font-family="system-ui,sans-serif" font-size="19" font-weight="700" fill="{th.text}">'
        f'{xml_escape(model_name)} — Multi-Head Attention Heatmaps</text>',
        f'<text x="28" y="55" font-family="system-ui,sans-serif" font-size="11.5" fill="{th.muted}">'
        f'Captured real attention matrices (Plasma colormap · Shannon entropy H per head)</text>',
    ]

    for li, rec in enumerate(records):
        ry = header_h + 18.0 + li * row_h
        parts.append(
            f'<text x="28" y="{ry + 16:.1f}" font-family="system-ui,sans-serif" font-size="13" font-weight="700" fill="{th.text}">'
            f'{xml_escape(rec.layer_name)} ({rec.num_heads} heads · seq={rec.seq_len})</text>'
        )
        tx = 28.0
        for hi, mat in enumerate(rec.matrices):
            my = ry + 28.0
            parts.append(render_matrix_svg(mat, tx, my, tile, tile, cmap="plasma"))
            parts.append(
                f'<rect x="{tx:.1f}" y="{my:.1f}" width="{tile:.1f}" height="{tile:.1f}" fill="none" stroke="{th.border}"/>'
            )
            parts.append(
                f'<text x="{tx:.1f}" y="{my + tile + 16:.1f}" font-family="ui-monospace,Consolas,monospace" font-size="10.5" fill="{th.muted}">'
                f'Head {hi} · H={rec.head_entropies[hi]:.3f}</text>'
            )
            tx += tile + gap

    parts.append("</svg>\n")
    return "".join(parts)


_HEAD_COLORS = [
    "#7C3AED",
    "#2563EB",
    "#059669",
    "#DC2626",
    "#D97706",
    "#0891B2",
    "#DB2777",
    "#4F46E5",
]


def render_attention_arcs_svg(
    model_name: str,
    record: AttentionRecord,
    *,
    tokens: list[str] | None = None,
    head_indices: list[int] | None = None,
    min_weight: float = 0.06,
) -> str:
    """Renders Vaswani et al. (2017) Figures 3–5 style bipartite attention arcs.

    Left column: query tokens. Right column: key tokens. Line opacity is
    proportional to the real attention weight; color identifies each head.
    """
    n_tok = len(record.matrices[0]) if record.matrices else 0
    if n_tok == 0:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="520" height="100" viewBox="0 0 520 100">'
            f'<rect width="520" height="100" fill="#FFFFFF"/></svg>\n'
        )
    tok_labels = tokens[:n_tok] if tokens and len(tokens) >= n_tok else [f"t{i}" for i in range(n_tok)]
    heads = head_indices if head_indices is not None else list(range(len(record.matrices)))

    row_h = 22.0
    top_pad = 58.0
    left_x = 128.0
    right_x = 352.0
    width = 480.0
    height = top_pad + n_tok * row_h + 44.0

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" viewBox="0 0 {width:.0f} {height:.0f}">',
        f'<rect width="{width:.0f}" height="{height:.0f}" fill="#FFFFFF"/>',
        f'<text x="24" y="28" font-family="Georgia,serif" font-size="14" font-weight="700" fill="#111827">'
        f'{xml_escape(record.layer_name)} — Attention Flow</text>',
        f'<text x="24" y="44" font-family="Georgia,serif" font-size="10.5" font-style="italic" fill="#4B5563">'
        f'Opacity ∝ attention weight · Color = head ({len(heads)} shown)</text>',
    ]

    # Weighted bipartite lines (drawn behind labels)
    for hi in heads:
        if hi < 0 or hi >= len(record.matrices):
            continue
        color = _HEAD_COLORS[hi % len(_HEAD_COLORS)]
        mat = record.matrices[hi]
        for q_idx, row in enumerate(mat):
            y1 = top_pad + q_idx * row_h
            for k_idx, w in enumerate(row):
                if w < min_weight:
                    continue
                y2 = top_pad + k_idx * row_h
                alpha = min(0.95, max(0.08, float(w) * 1.4))
                sw = 0.8 + min(2.6, float(w) * 3.0)
                parts.append(
                    f'<line x1="{left_x:.1f}" y1="{y1:.1f}" x2="{right_x:.1f}" y2="{y2:.1f}" '
                    f'stroke="{color}" stroke-opacity="{alpha:.2f}" stroke-width="{sw:.2f}"/>'
                )

    # Token columns (left query, right key)
    for i, tok in enumerate(tok_labels):
        y = top_pad + i * row_h + 4.0
        parts.append(
            f'<text x="{left_x - 8:.1f}" y="{y:.1f}" text-anchor="end" font-family="Georgia,serif" font-size="11" fill="#111827">{xml_escape(tok)}</text>'
        )
        parts.append(
            f'<text x="{right_x + 8:.1f}" y="{y:.1f}" text-anchor="start" font-family="Georgia,serif" font-size="11" fill="#111827">{xml_escape(tok)}</text>'
        )

    cap_y = height - 16.0
    parts.append(
        f'<text x="{width * 0.5:.1f}" y="{cap_y:.1f}" text-anchor="middle" font-family="Georgia,serif" font-size="11" fill="#111827">'
        f'Figure: {xml_escape(model_name)} self-attention arcs (Vaswani et al., 2017 style).</text>'
    )
    parts.append("</svg>\n")
    return "".join(parts)
