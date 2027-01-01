"""Real intermediate activation & CNN feature-map capture and SVG rendering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .svg_util import get_theme, render_matrix_svg, xml_escape


@dataclass(frozen=True)
class ActivationRecord:
    """Captured statistics and optional downsampled 2D feature maps for one layer."""

    layer_name: str
    layer_type: str
    shape: tuple[int, ...]
    mean: float
    std: float
    min_val: float
    max_val: float
    sparsity_pct: float
    feature_maps: list[list[list[float]]]  # [channel][row][col]


def _unwrap_tensor(out: Any) -> Any:
    if isinstance(out, (tuple, list)) and out:
        return out[0]
    if isinstance(out, dict) and out:
        for k in ("logits", "last_hidden_state", "output", "out"):
            if k in out:
                return out[k]
        return next(iter(out.values()))
    return out


def _downsample_2d(tensor_2d: Any, max_dim: int = 12) -> list[list[float]]:
    import torch.nn.functional as F

    h, w = int(tensor_2d.shape[0]), int(tensor_2d.shape[1])
    if h > max_dim or w > max_dim:
        th, tw = min(h, max_dim), min(w, max_dim)
        small = F.interpolate(
            tensor_2d.detach().float().unsqueeze(0).unsqueeze(0),
            size=(th, tw),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
    else:
        small = tensor_2d.detach().float()
    return [[float(v) for v in row] for row in small.tolist()]


def capture_activations(
    model: Any,
    input_data: Any,
    *,
    max_layers: int = 8,
    max_channels: int = 6,
    layer_filter: set[str] | None = None,
) -> list[ActivationRecord]:
    """Runs a CPU forward pass with hooks and captures real activation records."""
    import torch

    records: list[ActivationRecord] = []
    handles: list[Any] = []

    def make_hook(name: str, ltype: str):
        def hook(_mod: Any, _inp: Any, out: Any) -> None:
            if len(records) >= max_layers:
                return
            t = _unwrap_tensor(out)
            if not torch.is_tensor(t) or t.numel() == 0:
                return
            tf = t.detach().float().cpu()
            fmaps: list[list[list[float]]] = []
            if tf.ndim == 4:
                c_total = int(tf.shape[1])
                c_count = min(c_total, max_channels)
                # Select highest-variance channels (more informative than blindly picking 0..k)
                variances = tf[0].flatten(1).var(dim=1, unbiased=False)
                top_idx = torch.topk(variances, k=c_count).indices.tolist()
                for c in top_idx:
                    fmaps.append(_downsample_2d(tf[0, int(c)], max_dim=12))
            elif tf.ndim == 3:
                fmaps.append(_downsample_2d(tf[0], max_dim=12))

            zeros = int((tf.abs() < 1e-6).sum().item())
            sparsity = 100.0 * zeros / max(int(tf.numel()), 1)
            records.append(
                ActivationRecord(
                    layer_name=name,
                    layer_type=ltype,
                    shape=tuple(int(d) for d in tf.shape),
                    mean=float(tf.mean().item()),
                    std=float(tf.std(unbiased=False).item()),
                    min_val=float(tf.min().item()),
                    max_val=float(tf.max().item()),
                    sparsity_pct=sparsity,
                    feature_maps=fmaps,
                )
            )

        return hook

    target_types = (
        "Conv2d",
        "ConvTranspose2d",
        "BatchNorm2d",
        "LayerNorm",
        "ReLU",
        "GELU",
        "SiLU",
        "MaxPool2d",
        "Linear",
    )
    for name, mod in model.named_modules():
        if not name:
            continue
        if layer_filter is not None and name not in layer_filter:
            continue
        ltype = type(mod).__name__
        if ltype in target_types or layer_filter is not None:
            handles.append(mod.register_forward_hook(make_hook(name, ltype)))

    was_training = bool(model.training)
    try:
        model.eval()
        with torch.no_grad():
            model(input_data)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    return records


def render_activations_svg(
    model_name: str,
    records: list[ActivationRecord],
    *,
    style: str = "modern",
) -> str:
    """Renders captured feature-map grids and activation stats as a crisp SVG figure."""
    th = get_theme(style)
    if not records:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="160" viewBox="0 0 760 160">'
            f'<rect width="760" height="160" fill="{th.bg}"/>'
            f'<text x="32" y="56" font-family="system-ui,sans-serif" font-size="18" font-weight="700" fill="{th.text}">'
            f'{xml_escape(model_name)} — Activations</text>'
            f'<text x="32" y="96" font-family="system-ui,sans-serif" font-size="13" fill="{th.muted}">'
            f'No intermediate activations were captured for this model / input.</text></svg>\n'
        )

    tile = 68.0
    tile_gap = 8.0
    row_h = 104.0
    header_h = 74.0
    max_cols = max((len(r.feature_maps) for r in records), default=1)
    width = max(840.0, 320.0 + max_cols * (tile + tile_gap) + 40.0)
    height = header_h + len(records) * row_h + 28.0

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" viewBox="0 0 {width:.0f} {height:.0f}">',
        f'<rect width="{width:.0f}" height="{height:.0f}" fill="{th.bg}"/>',
        f'<rect width="{width:.0f}" height="{header_h:.0f}" fill="{th.surface}"/>',
        f'<line x1="0" y1="{header_h:.0f}" x2="{width:.0f}" y2="{header_h:.0f}" stroke="{th.border}"/>',
        f'<text x="28" y="34" font-family="system-ui,sans-serif" font-size="19" font-weight="700" fill="{th.text}">'
        f'{xml_escape(model_name)} — Intermediate Activations &amp; Feature Maps</text>',
        f'<text x="28" y="55" font-family="system-ui,sans-serif" font-size="11.5" fill="{th.muted}">'
        f'Captured live via CPU forward hooks ({len(records)} layers · Viridis normalized per feature map)</text>',
    ]

    for idx, rec in enumerate(records):
        ry = header_h + 18.0 + idx * row_h
        parts.append(
            f'<rect x="20" y="{ry:.1f}" width="{width - 40:.1f}" height="{row_h - 14:.1f}" rx="8" fill="{th.surface}" stroke="{th.border}"/>'
        )
        shape_s = "[" + ", ".join(str(d) for d in rec.shape) + "]"
        parts.append(
            f'<text x="34" y="{ry + 24:.1f}" font-family="system-ui,sans-serif" font-size="12.5" font-weight="700" fill="{th.text}">'
            f'{xml_escape(rec.layer_name)}</text>'
        )
        parts.append(
            f'<text x="34" y="{ry + 42:.1f}" font-family="ui-monospace,Consolas,monospace" font-size="10.5" fill="{th.accent}">'
            f'{xml_escape(rec.layer_type)} · {xml_escape(shape_s)}</text>'
        )
        parts.append(
            f'<text x="34" y="{ry + 61:.1f}" font-family="ui-monospace,Consolas,monospace" font-size="10" fill="{th.muted}">'
            f'μ={rec.mean:+.3f}  σ={rec.std:.3f}  sparsity={rec.sparsity_pct:.1f}%</text>'
        )
        parts.append(
            f'<text x="34" y="{ry + 76:.1f}" font-family="ui-monospace,Consolas,monospace" font-size="9.5" fill="{th.muted}">'
            f'range=[{rec.min_val:.3f}, {rec.max_val:.3f}]</text>'
        )

        tx = 310.0
        for ch_idx, fmap in enumerate(rec.feature_maps):
            parts.append(render_matrix_svg(fmap, tx, ry + 11.0, tile, tile, cmap="viridis"))
            parts.append(
                f'<rect x="{tx:.1f}" y="{ry + 11.0:.1f}" width="{tile:.1f}" height="{tile:.1f}" fill="none" stroke="{th.border}" stroke-width="0.8"/>'
            )
            parts.append(
                f'<text x="{tx + 4:.1f}" y="{ry + 21:.1f}" font-family="ui-monospace,Consolas,monospace" font-size="8.5" fill="#ffffff" stroke="#000000" stroke-width="0.3">ch{ch_idx}</text>'
            )
            tx += tile + tile_gap

    parts.append("</svg>\n")
    return "".join(parts)
