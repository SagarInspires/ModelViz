"""Analysis & deep visualization modules for ModelViz 0.4."""

from .activations import ActivationRecord, capture_activations, render_activations_svg
from .attention import (
    AttentionRecord,
    capture_attention,
    render_attention_arcs_svg,
    render_attention_svg,
)
from .composer import FigureComposer, FigurePanel
from .interpretability import (
    AttributionResult,
    compute_gradcam_or_saliency,
    compute_input_saliency_tensor,
    compute_integrated_gradients,
    render_attribution_svg,
)
from .overview import collapse_to_stage_overview
from .parameters import render_parameter_analysis_svg
from .png_export import svg_to_png_bytes
from .quality import FigureQualityReport, evaluate_svg_quality
from .tensor_flow import render_tensor_flow_svg
from .themes import SCIENTIFIC_THEMES, ScientificTheme

__all__ = [
    "ActivationRecord",
    "AttentionRecord",
    "AttributionResult",
    "FigureComposer",
    "FigurePanel",
    "FigureQualityReport",
    "SCIENTIFIC_THEMES",
    "ScientificTheme",
    "capture_activations",
    "capture_attention",
    "collapse_to_stage_overview",
    "compute_gradcam_or_saliency",
    "compute_input_saliency_tensor",
    "compute_integrated_gradients",
    "evaluate_svg_quality",
    "render_activations_svg",
    "render_attention_arcs_svg",
    "render_attention_svg",
    "render_attribution_svg",
    "render_parameter_analysis_svg",
    "render_tensor_flow_svg",
    "svg_to_png_bytes",
]
