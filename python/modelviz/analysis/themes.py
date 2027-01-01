"""Original publication-oriented scientific figure themes for ModelViz 0.9.0.

All themes are original ModelViz design palettes inspired by scholarly publishing
conventions — not official publisher templates or claims of affiliation.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ScientificTheme:
    """Color, typography, and stroke tokens for scientific figures."""

    name: str
    display_name: str
    bg: str
    surface: str
    text: str
    muted: str
    border: str
    accent: str
    accent_alt: str
    font_title: str
    font_body: str
    font_mono: str
    stroke_width: float = 1.25


SCIENTIFIC_THEMES: dict[str, ScientificTheme] = {
    "nature_scientific": ScientificTheme(
        name="nature_scientific",
        display_name="Nature Scientific (Original)",
        bg="#FFFFFF",
        surface="#F8FAFC",
        text="#111827",
        muted="#4B5563",
        border="#CBD5E1",
        accent="#0F4C81",
        accent_alt="#0F766E",
        font_title="Georgia, 'Times New Roman', serif",
        font_body="system-ui, -apple-system, 'Segoe UI', Helvetica, sans-serif",
        font_mono="ui-monospace, Consolas, monospace",
    ),
    "ieee_technical": ScientificTheme(
        name="ieee_technical",
        display_name="IEEE Technical (Original)",
        bg="#FFFFFF",
        surface="#F1F5F9",
        text="#0F172A",
        muted="#334155",
        border="#64748B",
        accent="#1D4ED8",
        accent_alt="#B91C1C",
        font_title="Georgia, 'Times New Roman', serif",
        font_body="Helvetica, Arial, sans-serif",
        font_mono="ui-monospace, Consolas, monospace",
        stroke_width=1.4,
    ),
    "acm_research": ScientificTheme(
        name="acm_research",
        display_name="ACM Research (Original)",
        bg="#FFFFFF",
        surface="#F9FAFB",
        text="#18181B",
        muted="#52525B",
        border="#A1A1AA",
        accent="#0284C7",
        accent_alt="#7C3AED",
        font_title="Georgia, 'Times New Roman', serif",
        font_body="system-ui, sans-serif",
        font_mono="ui-monospace, Consolas, monospace",
    ),
    "springer_academic": ScientificTheme(
        name="springer_academic",
        display_name="Springer Academic (Original)",
        bg="#FFFFFF",
        surface="#F4F6F9",
        text="#1F2937",
        muted="#4B5563",
        border="#9CA3AF",
        accent="#1E40AF",
        accent_alt="#047857",
        font_title="Georgia, 'Times New Roman', serif",
        font_body="Helvetica, Arial, sans-serif",
        font_mono="ui-monospace, Consolas, monospace",
    ),
    "minimal_scientific": ScientificTheme(
        name="minimal_scientific",
        display_name="Minimal Scientific",
        bg="#FFFFFF",
        surface="#FFFFFF",
        text="#111827",
        muted="#6B7280",
        border="#D1D5DB",
        accent="#111827",
        accent_alt="#4B5563",
        font_title="Georgia, serif",
        font_body="system-ui, sans-serif",
        font_mono="ui-monospace, Consolas, monospace",
        stroke_width=1.1,
    ),
    "monochrome_publication": ScientificTheme(
        name="monochrome_publication",
        display_name="Monochrome Publication (Print-Safe)",
        bg="#FFFFFF",
        surface="#F3F4F6",
        text="#000000",
        muted="#404040",
        border="#000000",
        accent="#000000",
        accent_alt="#525252",
        font_title="Georgia, 'Times New Roman', serif",
        font_body="Helvetica, Arial, sans-serif",
        font_mono="ui-monospace, Consolas, monospace",
        stroke_width=1.35,
    ),
    "high_contrast": ScientificTheme(
        name="high_contrast",
        display_name="High Contrast Research (Colorblind-Aware)",
        bg="#FFFFFF",
        surface="#F8FAFC",
        text="#000000",
        muted="#1F2937",
        border="#000000",
        accent="#0072B2",  # Okabe-Ito blue
        accent_alt="#D55E00",  # Okabe-Ito vermilion
        font_title="system-ui, sans-serif",
        font_body="system-ui, sans-serif",
        font_mono="ui-monospace, Consolas, monospace",
        stroke_width=1.6,
    ),
}
