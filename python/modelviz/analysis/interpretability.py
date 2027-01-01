"""Real gradient-based interpretability (Input Saliency & Integrated Gradients)
using ``torch.autograd.grad`` so user parameter ``.grad`` buffers are NEVER modified.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .svg_util import get_theme, render_colorbar_svg, render_matrix_svg, xml_escape


@dataclass(frozen=True)
class AttributionResult:
    """Computed input saliency or Integrated Gradients attribution heatmap."""

    method: str
    target_desc: str
    heatmap: list[list[float]]
    input_preview: list[list[float]] | None = None
    completeness_error: float | None = None


def _unwrap_output(out: Any) -> Any:
    if isinstance(out, (tuple, list)) and out:
        return out[0]
    if isinstance(out, dict) and out:
        for k in ("logits", "last_hidden_state", "output", "out"):
            if k in out:
                return out[k]
        return next(iter(out.values()))
    return out


def _select_score(y: Any, target_index: int | None) -> tuple[Any, str]:
    if y.ndim == 2:
        idx = int(y[0].argmax().item()) if target_index is None else int(target_index)
        return y[0, idx], f"class logit[{idx}]"
    return y.mean(), "mean output"


def _downsample_2d(tensor_2d: Any, max_dim: int = 24) -> list[list[float]]:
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


def compute_input_saliency_tensor(
    model: Any,
    input_data: Any,
    *,
    target_index: int | None = None,
) -> tuple[Any, str]:
    """Returns exact signed input gradient tensor ``∂score/∂x`` without modifying ``p.grad``."""
    import torch

    was_training = bool(model.training)
    try:
        model.eval()
        x = input_data.detach().clone().requires_grad_(True)
        y = _unwrap_output(model(x))
        if not torch.is_tensor(y):
            raise ValueError("Model output does not contain a tensor")
        score, desc = _select_score(y, target_index)
        (grad,) = torch.autograd.grad(score, x, retain_graph=False, create_graph=False)
        return grad.detach(), desc
    finally:
        model.train(was_training)


def compute_integrated_gradients(
    model: Any,
    input_data: Any,
    *,
    steps: int = 32,
    baseline: Any | None = None,
    target_index: int | None = None,
) -> tuple[Any, float, str]:
    """Computes Integrated Gradients with Riemann midpoint approximation.

    Returns ``(attributions_tensor, completeness_error, target_desc)`` where
    ``completeness_error = |sum(IG) - (f(x) - f(baseline))|``.
    """
    import torch

    was_training = bool(model.training)
    try:
        model.eval()
        x = input_data.detach().float()
        base = torch.zeros_like(x) if baseline is None else baseline.detach().float()
        diff = x - base

        with torch.no_grad():
            y_base = _unwrap_output(model(base))
            y_x = _unwrap_output(model(x))
            idx = target_index
            if idx is None and y_x.ndim == 2:
                idx = int(y_x[0].argmax().item())
            f_base, _ = _select_score(y_base, idx)
            f_x, desc = _select_score(y_x, idx)

        acc_grad = torch.zeros_like(x)
        for k in range(steps):
            alpha = (k + 0.5) / float(steps)
            inp = (base + alpha * diff).detach().requires_grad_(True)
            y = _unwrap_output(model(inp))
            score, _ = _select_score(y, idx)
            (g,) = torch.autograd.grad(score, inp, retain_graph=False, create_graph=False)
            acc_grad = acc_grad + g.detach()

        avg_grad = acc_grad / float(steps)
        ig = diff * avg_grad
        completeness_error = float(abs(ig.sum().item() - (f_x.item() - f_base.item())))
        return ig, completeness_error, desc
    finally:
        model.train(was_training)


def compute_gradcam_or_saliency(
    model: Any,
    input_data: Any,
    *,
    target_index: int | None = None,
    method: str = "saliency",
) -> AttributionResult | None:
    """Computes genuine input saliency or Integrated Gradients on CPU."""
    import torch

    if not torch.is_tensor(input_data) or input_data.ndim != 4:
        return None

    if method == "integrated_gradients":
        ig, comp_err, desc = compute_integrated_gradients(
            model, input_data, steps=24, target_index=target_index
        )
        heat = ig[0].abs().max(dim=0).values
        label = "Integrated Gradients"
    else:
        grad, desc = compute_input_saliency_tensor(
            model, input_data, target_index=target_index
        )
        heat = grad[0].abs().max(dim=0).values
        comp_err = None
        label = "Input Saliency (|∂score/∂x|)"

    inp_prev = input_data[0].detach().float().mean(dim=0)
    return AttributionResult(
        method=label,
        target_desc=desc,
        heatmap=_downsample_2d(heat, max_dim=24),
        input_preview=_downsample_2d(inp_prev, max_dim=24),
        completeness_error=comp_err,
    )


def render_attribution_svg(
    model_name: str,
    result: AttributionResult | None,
    *,
    style: str = "modern",
) -> str:
    """Renders side-by-side input preview, attribution heatmap, and vector colorbar."""
    th = get_theme(style)
    if result is None:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="150" viewBox="0 0 760 150">'
            f'<rect width="760" height="150" fill="{th.bg}"/>'
            f'<text x="28" y="54" font-family="system-ui,sans-serif" font-size="18" font-weight="700" fill="{th.text}">'
            f'{xml_escape(model_name)} — Interpretability</text>'
            f'<text x="28" y="92" font-family="system-ui,sans-serif" font-size="13" fill="{th.muted}">'
            f'Attribution requires a 4D floating-point input tensor (NCHW).</text></svg>\n'
        )

    width = 680.0
    height = 360.0
    header_h = 74.0
    tile = 200.0
    sub_extra = (
        f" · Completeness Δ={result.completeness_error:.2e}"
        if result.completeness_error is not None
        else ""
    )
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" viewBox="0 0 {width:.0f} {height:.0f}">',
        f'<rect width="{width:.0f}" height="{height:.0f}" fill="{th.bg}"/>',
        f'<rect width="{width:.0f}" height="{header_h:.0f}" fill="{th.surface}"/>',
        f'<line x1="0" y1="{header_h:.0f}" x2="{width:.0f}" y2="{header_h:.0f}" stroke="{th.border}"/>',
        f'<text x="28" y="34" font-family="system-ui,sans-serif" font-size="19" font-weight="700" fill="{th.text}">'
        f'{xml_escape(model_name)} — {xml_escape(result.method)}</text>',
        f'<text x="28" y="55" font-family="system-ui,sans-serif" font-size="11.5" fill="{th.muted}">'
        f'Target: {xml_escape(result.target_desc)} · Computed via torch.autograd.grad{xml_escape(sub_extra)}</text>',
    ]

    if result.input_preview is not None:
        parts.append(render_matrix_svg(result.input_preview, 44.0, 98.0, tile, tile, cmap="viridis"))
        parts.append(f'<rect x="44" y="98" width="{tile:.0f}" height="{tile:.0f}" fill="none" stroke="{th.border}"/>')
        parts.append(
            f'<text x="144" y="316" text-anchor="middle" font-family="system-ui,sans-serif" font-size="11.5" fill="{th.muted}">Input (channel mean)</text>'
        )

    flat = [v for row in result.heatmap for v in row]
    hi = max(flat) if flat else 1.0
    parts.append(render_matrix_svg(result.heatmap, 310.0, 98.0, tile, tile, cmap="plasma"))
    parts.append(f'<rect x="310" y="98" width="{tile:.0f}" height="{tile:.0f}" fill="none" stroke="{th.border}"/>')
    parts.append(
        f'<text x="410" y="316" text-anchor="middle" font-family="system-ui,sans-serif" font-size="11.5" fill="{th.muted}">Attribution Magnitude</text>'
    )
    parts.append(
        render_colorbar_svg(310.0, 326.0, tile, 10.0, lo=0.0, hi=hi, cmap="plasma", theme=th)
    )
    parts.append("</svg>\n")
    return "".join(parts)
