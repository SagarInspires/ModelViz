"""Automated SVG figure quality evaluator for ModelViz 0.9.3.

Explicitly separates:
- ``verified_checks``: deterministic structural properties verified programmatically.
- ``warnings``: heuristic readability or layout concerns.
- ``requires_human_review``: properties that cannot be proven by automated SVG inspection alone.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from typing import Any

_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)")


@dataclass(frozen=True)
class FigureQualityReport:
    """Automated readability and structural quality metrics for an SVG figure."""

    xml_valid: bool
    width: float
    height: float
    aspect_ratio: float
    element_count: int
    text_count: int
    min_font_size: float
    has_caption: bool
    has_arrowheads: bool
    out_of_canvas_count: int
    overlapping_text_estimate: int
    svg_validity: str
    layout_quality: str
    label_readability: str
    graph_fidelity: str
    verified_checks: list[str]
    warnings: list[str]
    requires_human_review: list[str]
    score: int  # 0..100 heuristic (SVG/layout only; NEVER measures scientific correctness)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_svg_quality(svg: str) -> FigureQualityReport:
    """Evaluates an SVG string for XML validity, readability, bounds, arrowheads, and labels."""
    warnings: list[str] = []
    verified: list[str] = []
    human = [
        "Scientific accuracy of depicted operations, tensor shapes, and equations",
        "Visual balance and aesthetic clarity at target publication column width",
        "Connector routing clarity and residual path clearance across complex spans",
        "Panel alignment and typographic hierarchy",
    ]
    try:
        root = ET.fromstring(svg)
    except ET.ParseError as exc:
        return FigureQualityReport(
            xml_valid=False,
            width=0.0,
            height=0.0,
            aspect_ratio=0.0,
            element_count=0,
            text_count=0,
            min_font_size=0.0,
            has_caption=False,
            has_arrowheads=False,
            out_of_canvas_count=0,
            overlapping_text_estimate=0,
            svg_validity="invalid",
            layout_quality="unknown",
            label_readability="unknown",
            graph_fidelity="not_assessed_by_svg_check",
            verified_checks=[],
            warnings=[f"Invalid XML: {exc}"],
            requires_human_review=human,
            score=0,
        )
    verified.append("well_formed_xml")

    vb = root.attrib.get("viewBox", "")
    nums = [float(v) for v in _NUM_RE.findall(vb)]
    if len(nums) == 4:
        w, h = max(1.0, nums[2]), max(1.0, nums[3])
        verified.append("explicit_viewbox")
    else:
        w = float((_NUM_RE.findall(root.attrib.get("width", "0")) or [0])[0])
        h = float((_NUM_RE.findall(root.attrib.get("height", "0")) or [0])[0])
        warnings.append("Missing explicit viewBox attribute; scaling may be inconsistent.")
    aspect = round(w / max(h, 1.0), 3)

    elems = list(root.iter())
    texts = [e for e in elems if e.tag.endswith("text")]
    markers = [e for e in elems if e.tag.endswith("marker")]
    connectors = [e for e in elems if e.tag.split("}", 1)[-1] in ("line", "path", "polyline")]
    has_arrowheads = bool(markers)

    font_sizes: list[float] = []
    text_anchors: list[tuple[float, float]] = []
    has_caption = False
    out_of_canvas = 0
    for elem in elems:
        tag = elem.tag.split("}", 1)[-1]
        if tag == "rect" and "transform" not in elem.attrib:
            try:
                rx = float(elem.attrib.get("x", 0))
                ry = float(elem.attrib.get("y", 0))
                rw = float(elem.attrib.get("width", 0))
                rh = float(elem.attrib.get("height", 0))
                if rx < -5 or ry < -5 or (rx + rw) > w + 10 or (ry + rh) > h + 10:
                    out_of_canvas += 1
            except ValueError:
                pass
        if tag == "text":
            txt = "".join(elem.itertext()).strip()
            if txt.lower().startswith("figure "):
                has_caption = True
            fs_raw = elem.attrib.get("font-size")
            if fs_raw:
                found = _NUM_RE.findall(fs_raw)
                if found:
                    font_sizes.append(float(found[0]))
            try:
                tx = float(elem.attrib.get("x", 0))
                ty = float(elem.attrib.get("y", 0))
                if txt:
                    text_anchors.append((tx, ty))
            except ValueError:
                pass

    # Heuristic text-anchor proximity overlap count (same baseline within 6px & 28px horizontally)
    overlapping_texts = 0
    for i in range(len(text_anchors)):
        x1, y1 = text_anchors[i]
        for j in range(i + 1, len(text_anchors)):
            x2, y2 = text_anchors[j]
            if abs(y1 - y2) < 6.0 and abs(x1 - x2) < 18.0:
                overlapping_texts += 1

    min_fs = min(font_sizes) if font_sizes else 0.0
    score = 100
    if aspect > 4.5 or aspect < 0.25:
        warnings.append(f"Extreme aspect ratio ({aspect:.2f}); consider stage overview collapse.")
        score -= 20
    if min_fs and min_fs < 8.5:
        warnings.append(f"Very small font size detected ({min_fs:.1f}px < 8.5px).")
        score -= 15
    elif min_fs >= 8.5:
        verified.append("readable_min_font_size")
    if not texts:
        warnings.append("SVG contains no text labels.")
        score -= 25
    else:
        verified.append("contains_text_labels")
    if not has_caption:
        warnings.append("No 'Figure ...' caption detected.")
        score -= 5
    else:
        verified.append("has_figure_caption")
    if w > 3200:
        warnings.append(f"Wide canvas ({w:.0f}px) may be compressed when embedded in a column.")
        score -= 15
    if h > 2400:
        warnings.append(f"Tall canvas ({h:.0f}px) may exceed a single page height.")
        score -= 10
    if out_of_canvas > 0:
        warnings.append(f"{out_of_canvas} rect element(s) extend outside viewBox bounds.")
        score -= min(20, out_of_canvas * 5)
    else:
        verified.append("rects_within_canvas")
    if connectors and not has_arrowheads:
        warnings.append("Connectors present without SVG <marker> arrowhead definitions.")
        score -= 5
    elif has_arrowheads:
        verified.append("arrowheads_defined")
    if overlapping_texts > 0:
        warnings.append(f"{overlapping_texts} text label pair(s) share very close anchor coordinates.")
        score -= min(15, overlapping_texts * 3)
    else:
        verified.append("no_coincident_text_anchors")

    svg_validity = "valid"
    layout_quality = (
        "poor" if (aspect > 4.5 or aspect < 0.25 or w > 3200 or out_of_canvas > 0)
        else "warning" if (h > 2400 or not has_arrowheads and bool(connectors))
        else "good"
    )
    label_readability = (
        "poor" if (not texts or (min_fs and min_fs < 8.5))
        else "warning" if (overlapping_texts > 0 or not has_caption)
        else "good"
    )
    graph_fidelity = "not_assessed_by_svg_check"

    return FigureQualityReport(
        xml_valid=True,
        width=round(w, 1),
        height=round(h, 1),
        aspect_ratio=aspect,
        element_count=len(elems),
        text_count=len(texts),
        min_font_size=round(min_fs, 2),
        has_caption=has_caption,
        has_arrowheads=has_arrowheads,
        out_of_canvas_count=out_of_canvas,
        overlapping_text_estimate=overlapping_texts,
        svg_validity=svg_validity,
        layout_quality=layout_quality,
        label_readability=label_readability,
        graph_fidelity=graph_fidelity,
        verified_checks=verified,
        warnings=warnings,
        requires_human_review=human,
        score=max(0, score),
    )
