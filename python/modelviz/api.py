"""Public high-level Python API for ModelViz."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal


def _atomic_write_text(dest: Path, content: str) -> None:
    """Writes ``content`` to a sibling temp file then atomically replaces ``dest``."""
    _atomic_write_bytes(dest, content.encode("utf-8"))


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    """Writes binary ``data`` to a sibling temp file then atomically replaces ``dest``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".modelviz_", suffix=".tmp", dir=str(dest.parent)
    )
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp_name, dest)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise

from .adapters import extract_model
from .backend import compare_ir_via_rust, render_ir_via_rust, validate_ir_via_rust
from .exceptions import ExtractionError
from .ir import ModelIR

StyleName = Literal["atlas", "paper", "modern", "scientific", "technical"]
OutputFormat = Literal["svg", "html", "json"]


@dataclass(frozen=True)
class ModelReport:
    """Rendered visual report backed by the Rust core."""

    model_name: str
    ir: ModelIR
    style: str
    svg: str
    html: str | None = None
    validation: dict[str, Any] | None = None

    def to_svg(self) -> str:
        """Returns the rendered SVG markup."""
        return self.svg

    def to_html(self) -> str:
        """Returns the interactive HTML explorer (renders on demand if needed)."""
        if self.html is not None:
            return self.html
        return render_ir_via_rust(self.ir.to_dict(), style=self.style, fmt="html")

    def to_json(self) -> str:
        """Returns the deterministic JSON IR."""
        return json.dumps(self.ir.to_dict(), indent=2, ensure_ascii=False)

    def to_png(self, *, scale: float = 2.0) -> bytes:
        """Rasterizes the rendered SVG to PNG bytes (uses ``cairosvg`` or Pillow)."""
        from .analysis.png_export import svg_to_png_bytes

        return svg_to_png_bytes(self.to_svg(), scale=scale)

    def save(self, path: str | Path, *, scale: float = 2.0) -> Path:
        """Saves this report based on extension (``.svg``, ``.png``, ``.html``, ``.json``)."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        suffix = dest.suffix.lower()
        if suffix == ".svg":
            _atomic_write_text(dest, self.to_svg())
        elif suffix == ".png":
            _atomic_write_bytes(dest, self.to_png(scale=scale))
        elif suffix in {".html", ".htm"}:
            _atomic_write_text(dest, self.to_html())
        elif suffix == ".json":
            _atomic_write_text(dest, self.to_json())
        else:
            raise ExtractionError(
                f"Unsupported output extension '{suffix}'. Use .svg, .png, .html, or .json."
            )
        return dest


@dataclass(frozen=True)
class ResearchReport:
    """Coordinated multi-figure research package generated from a single model."""

    model_name: str
    files: dict[str, str]

    def save(self, directory: str | Path) -> Path:
        """Writes all coordinated research figures atomically into ``directory``."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        for filename, content in self.files.items():
            _atomic_write_text(out_dir / filename, content)
        return out_dir


def _as_ir(model: Any, input_shape: tuple[int, ...] | None = None) -> ModelIR:
    if isinstance(model, ModelIR):
        return model
    return extract_model(model, input_shape=input_shape)


def draw(
    model: Any,
    *,
    input_shape: tuple[int, ...] | None = None,
    input_data: Any | None = None,
    style: StyleName = "modern",
    show_shapes: bool = True,
    show_params: bool = True,
    show_legend: bool = True,
    show_header: bool = True,
    include_html: bool = False,
) -> ModelReport:
    """Extracts ``model`` into the Universal Model IR and renders it with Rust."""
    if input_shape is None and input_data is not None and hasattr(input_data, "shape"):
        input_shape = tuple(int(d) for d in input_data.shape)
    ir = _as_ir(model, input_shape=input_shape)
    ir_dict = ir.to_dict()
    svg = render_ir_via_rust(
        ir_dict,
        style=style,
        fmt="svg",
        show_shapes=show_shapes,
        show_params=show_params,
        show_legend=show_legend,
        show_header=show_header,
    )
    html = (
        render_ir_via_rust(ir_dict, style=style, fmt="html") if include_html else None
    )
    validation = validate_ir_via_rust(ir_dict)
    return ModelReport(
        model_name=ir.name,
        ir=ir,
        style=style,
        svg=svg,
        html=html,
        validation=validation,
    )


def validate(
    model: Any,
    *,
    input_shape: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Validates a model's extracted IR using the Rust validator."""
    ir = _as_ir(model, input_shape=input_shape)
    return validate_ir_via_rust(ir.to_dict())


def compare(
    model_a: Any,
    model_b: Any,
    *,
    input_shape_a: tuple[int, ...] | None = None,
    input_shape_b: tuple[int, ...] | None = None,
    style: StyleName = "modern",
) -> ModelReport:
    """Creates a side-by-side comparison figure for two models."""
    ir_a = _as_ir(model_a, input_shape=input_shape_a)
    ir_b = _as_ir(model_b, input_shape=input_shape_b)
    svg = compare_ir_via_rust(ir_a.to_dict(), ir_b.to_dict(), style=style)
    return ModelReport(
        model_name=f"{ir_a.name} vs {ir_b.name}",
        ir=ir_a,
        style=style,
        svg=svg,
    )


def research_report(
    model: Any,
    *,
    input_shape: tuple[int, ...] | None = None,
) -> ResearchReport:
    """Generates a coordinated research figure set from one inspected model."""
    ir = _as_ir(model, input_shape=input_shape)
    ir_dict = ir.to_dict()
    validation = validate_ir_via_rust(ir_dict)

    files = {
        "01_architecture_modern.svg": render_ir_via_rust(
            ir_dict, style="modern", fmt="svg"
        ),
        "02_architecture_scientific.svg": render_ir_via_rust(
            ir_dict, style="scientific", fmt="svg"
        ),
        "03_computational_technical.svg": render_ir_via_rust(
            ir_dict, style="technical", fmt="svg"
        ),
        "04_model_summary.json": json.dumps(ir_dict, indent=2, ensure_ascii=False),
        "05_validation.json": json.dumps(validation, indent=2, ensure_ascii=False),
        "report.html": render_ir_via_rust(ir_dict, style="modern", fmt="html"),
    }
    return ResearchReport(model_name=ir.name, files=files)


def visualize(
    model: Any,
    *,
    input_data: Any | None = None,
    outputs: list[str] | tuple[str, ...] = (
        "architecture",
        "activations",
        "attention",
        "tensor_flow",
        "parameters",
        "saliency",
    ),
    style: StyleName = "modern",
) -> ResearchReport:
    """Unified ModelViz 0.4 deep visualization pipeline.

    Extracts architecture IR via Rust AND captures live PyTorch activations,
    multi-head attention weights, runtime tensor shapes, layer-wise parameter
    distribution, and gradient saliency when ``input_data`` is supplied.
    """
    from .analysis import (
        FigureComposer,
        capture_activations,
        capture_attention,
        collapse_to_stage_overview,
        compute_gradcam_or_saliency,
        render_activations_svg,
        render_attention_svg,
        render_attribution_svg,
        render_parameter_analysis_svg,
        render_tensor_flow_svg,
    )

    from .discovery import describe_input_data, validate_input_data

    validate_input_data(model, input_data)
    input_shape: tuple[int, ...] | None = None
    if input_data is not None and hasattr(input_data, "shape"):
        input_shape = tuple(int(d) for d in input_data.shape)

    ir = _as_ir(model, input_shape=input_shape)
    ir_dict = ir.to_dict()
    wanted = {o.lower() for o in outputs}
    files: dict[str, str] = {}
    panels_html: list[str] = []
    skipped: dict[str, str] = {}

    is_torch_module = any(
        b.__module__.startswith("torch.nn") and b.__name__ == "Module"
        for b in type(model).__mro__
    )

    act_records = None
    if input_data is not None and is_torch_module and (
        "activations" in wanted or "tensor_flow" in wanted
    ):
        act_records = capture_activations(model, input_data)

    if "architecture" in wanted:
        overview_ir = collapse_to_stage_overview(ir)
        if len(overview_ir.nodes) < len(ir.nodes):
            overview_svg = render_ir_via_rust(overview_ir.to_dict(), style=style, fmt="svg")
            detailed_svg = render_ir_via_rust(ir_dict, style=style, fmt="svg")
            files["01_architecture.svg"] = overview_svg
            files["01_architecture_detailed.svg"] = detailed_svg
            panels_html.append(
                f'<section class="panel"><h2>01 · Architecture Overview</h2>{overview_svg}</section>'
            )
        else:
            arch_svg = render_ir_via_rust(ir_dict, style=style, fmt="svg")
            files["01_architecture.svg"] = arch_svg
            panels_html.append(
                f'<section class="panel"><h2>01 · Architecture</h2>{arch_svg}</section>'
            )

    if "activations" in wanted and act_records is not None:
        act_svg = render_activations_svg(ir.name, act_records, style=style)
        files["02_activations.svg"] = act_svg
        panels_html.append(f'<section class="panel"><h2>02 · Activations &amp; Feature Maps</h2>{act_svg}</section>')

    if "attention" in wanted and input_data is not None and is_torch_module:
        attn_records = capture_attention(model, input_data)
        if attn_records:
            attn_svg = render_attention_svg(ir.name, attn_records, style=style)
            files["03_attention.svg"] = attn_svg
            panels_html.append(f'<section class="panel"><h2>03 · Attention Heatmaps</h2>{attn_svg}</section>')

    if "tensor_flow" in wanted:
        tf_svg = render_tensor_flow_svg(ir, activations=act_records, style=style)
        files["04_tensor_flow.svg"] = tf_svg
        panels_html.append(f'<section class="panel"><h2>04 · Tensor Flow</h2>{tf_svg}</section>')

    if "parameters" in wanted:
        p_svg = render_parameter_analysis_svg(ir, style=style)
        files["05_parameters.svg"] = p_svg
        panels_html.append(f'<section class="panel"><h2>05 · Parameter Analysis</h2>{p_svg}</section>')

    if "saliency" in wanted and input_data is not None and is_torch_module:
        attr = compute_gradcam_or_saliency(model, input_data, method="saliency")
        if attr is not None:
            s_svg = render_attribution_svg(ir.name, attr, style=style)
            files["06_saliency.svg"] = s_svg
            panels_html.append(f'<section class="panel"><h2>06 · Saliency Map</h2>{s_svg}</section>')

    if "integrated_gradients" in wanted and input_data is not None and is_torch_module:
        ig_attr = compute_gradcam_or_saliency(
            model, input_data, method="integrated_gradients"
        )
        if ig_attr is not None:
            ig_svg = render_attribution_svg(ir.name, ig_attr, style=style)
            files["07_integrated_gradients.svg"] = ig_svg
            panels_html.append(
                f'<section class="panel"><h2>07 · Integrated Gradients</h2>{ig_svg}</section>'
            )

    # Compose coordinated multi-panel publication plate
    composer = FigureComposer(
        title=f"{ir.name} — ModelViz Publication Plate",
        subtitle=f"Family: {ir.family} · Provenance: {ir.provenance.framework} ({ir.provenance.extraction_mode}) · Style: {style}",
        style=style,
    )
    panel_labels = "ABCDEFGH"
    p_idx = 0
    for key, title in (
        ("01_architecture.svg", "Architecture Graph"),
        ("02_activations.svg", "Top-Variance Feature Maps"),
        ("03_attention.svg", "Multi-Head Attention Heatmaps"),
        ("04_tensor_flow.svg", "Tensor Flow & Dimensionality"),
        ("05_parameters.svg", "Parameter Distribution"),
        ("06_saliency.svg", "Input Saliency"),
        ("07_integrated_gradients.svg", "Integrated Gradients"),
    ):
        if key in files and p_idx < len(panel_labels):
            composer.add_panel(panel_labels[p_idx], title, files[key])
            p_idx += 1
    if composer.panels:
        plate_svg = composer.render()
        files["00_publication_plate.svg"] = plate_svg
        try:
            from .analysis.png_export import svg_to_png_bytes

            _ = svg_to_png_bytes
        except Exception:
            pass

    validation = validate_ir_via_rust(ir_dict)
    for req_name, fname in (
        ("activations", "02_activations.svg"),
        ("attention", "03_attention.svg"),
        ("saliency", "06_saliency.svg"),
        ("integrated_gradients", "07_integrated_gradients.svg"),
    ):
        if req_name in wanted and fname not in files:
            skipped[req_name] = (
                "requires CPU input_data tensor"
                if input_data is None
                else "not applicable or no matching layer captured"
            )

    manifest = {
        "model_name": ir.name,
        "framework": ir.provenance.framework,
        "framework_version": ir.provenance.framework_version,
        "extraction_mode": ir.provenance.extraction_mode,
        "style": style,
        "input_data": describe_input_data(input_data),
        "generated_files": sorted(files.keys()),
        "skipped": skipped,
        "validation": validation,
    }
    files["manifest.json"] = json.dumps(manifest, indent=2, ensure_ascii=False)
    files["model_ir.json"] = json.dumps(ir_dict, indent=2, ensure_ascii=False)
    files["validation.json"] = json.dumps(validation, indent=2, ensure_ascii=False)

    import html as html_lib

    safe_name = html_lib.escape(ir.name)
    safe_style = html_lib.escape(style)
    bg = "#0b1120" if style == "modern" else "#f8fafc"
    fg = "#f1f5f9" if style == "modern" else "#0f172a"
    card = "#111827" if style == "modern" else "#ffffff"
    bdr = "#1f2937" if style == "modern" else "#cbd5e1"
    files["report.html"] = (
        f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"/>'
        f'<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; img-src data:;"/>'
        f'<title>{safe_name} — ModelViz Deep Report</title>'
        f'<style>body{{margin:0;padding:24px;font-family:system-ui,sans-serif;background:{bg};color:{fg};}}'
        f'h1{{margin:0 0 6px;}}p.sub{{margin:0 0 24px;opacity:.75;font-size:13px;}}'
        f'.panel{{background:{card};border:1px solid {bdr};border-radius:10px;padding:16px;margin-bottom:20px;overflow-x:auto;}}'
        f'.panel h2{{margin:0 0 12px;font-size:13px;text-transform:uppercase;letter-spacing:.06em;opacity:.8;}}</style></head>'
        f'<body><h1>{safe_name}</h1>'
        f'<p class="sub">ModelViz Deep Visualization Report · Style: {safe_style} · Valid: {bool(validation.get("is_valid"))}</p>'
        + "\n".join(panels_html)
        + "</body></html>\n"
    )
    return ResearchReport(model_name=ir.name, files=files)
