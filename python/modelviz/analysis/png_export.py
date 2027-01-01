"""SVG-to-PNG rasterizer supporting optional ``cairosvg`` with a built-in Pillow fallback.

Zero mandatory dependencies: ModelViz keeps SVG as its primary vector format
and converts to crisp PNGs on demand via ``report.save("figure.png")``.
"""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET

from ..exceptions import ExtractionError

_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)")
_COLOR_RE = re.compile(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
_RGBA_RE = re.compile(r"^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*([0-9.]+))?\s*\)$")
_TRANSLATE_RE = re.compile(r"translate\(\s*([-+0-9.]+)[,\s]+([-+0-9.]+)\s*\)")
_SCALE_RE = re.compile(r"scale\(\s*([-+0-9.]+)(?:[,\s]+([-+0-9.]+))?\s*\)")


def _parse_color(raw: str | None) -> tuple[int, int, int, int] | None:
    if not raw or raw in {"none", "transparent"} or raw.startswith("url("):
        return None
    s = raw.strip()
    m = _COLOR_RE.match(s)
    if m:
        h = m.group(1)
        if len(h) == 3:
            h = "".join(ch * 2 for ch in h)
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 255)
    m2 = _RGBA_RE.match(s)
    if m2:
        a = int(round(float(m2.group(4)) * 255)) if m2.group(4) is not None else 255
        return (int(m2.group(1)), int(m2.group(2)), int(m2.group(3)), max(0, min(255, a)))
    return None


def _local(tag: str) -> str:
    return tag.split("}", 1)[-1]


def _render_with_pillow(svg: str, *, scale: float = 2.0) -> bytes:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as exc:
        raise ExtractionError(
            "PNG export requires Pillow or cairosvg. Install with: pip install \"modelviz[png]\""
        ) from exc

    root = ET.fromstring(svg)
    vb = root.attrib.get("viewBox")
    if vb:
        nums = [float(v) for v in _NUM_RE.findall(vb)]
        w = max(1.0, nums[2]) if len(nums) == 4 else 800.0
        h = max(1.0, nums[3]) if len(nums) == 4 else 400.0
    else:
        w = float(_NUM_RE.findall(root.attrib.get("width", "800"))[0])
        h = float(_NUM_RE.findall(root.attrib.get("height", "400"))[0])

    # Cap raster dimensions to avoid excessive memory allocation on huge diagrams
    max_side = 6000.0
    eff_scale = min(scale, max_side / max(w, h, 1.0))
    px_w = max(1, int(round(w * eff_scale)))
    px_h = max(1, int(round(h * eff_scale)))

    img = Image.new("RGBA", (px_w, px_h), (255, 255, 255, 255))
    draw = ImageDraw.Draw(img, "RGBA")

    font_cache: dict[int, object] = {}

    def get_font(size_px: float) -> object:
        sz = max(7, min(72, int(round(size_px))))
        if sz not in font_cache:
            for candidate in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
                try:
                    font_cache[sz] = ImageFont.truetype(candidate, sz)
                    break
                except OSError:
                    continue
            else:
                font_cache[sz] = ImageFont.load_default()
        return font_cache[sz]

    def walk(elem: ET.Element, ox: float, oy: float, sx: float, sy: float) -> None:
        tag = _local(elem.tag)
        if tag in {"defs", "marker", "filter", "pattern"}:
            return
        tr = elem.attrib.get("transform", "")
        if tr:
            tm = _TRANSLATE_RE.search(tr)
            if tm:
                ox += float(tm.group(1)) * sx
                oy += float(tm.group(2)) * sy
            sm = _SCALE_RE.search(tr)
            if sm:
                nsx = float(sm.group(1))
                nsy = float(sm.group(2)) if sm.group(2) else nsx
                sx *= nsx
                sy *= nsy

        if tag == "rect":
            x = ox + float(elem.attrib.get("x", 0)) * sx
            y = oy + float(elem.attrib.get("y", 0)) * sy
            rw = float(elem.attrib.get("width", 0)) * sx
            rh = float(elem.attrib.get("height", 0)) * sy
            rx = float(elem.attrib.get("rx", 0)) * sx
            fill = _parse_color(elem.attrib.get("fill"))
            stroke = _parse_color(elem.attrib.get("stroke"))
            sw = max(1, int(round(float(elem.attrib.get("stroke-width", 1)) * sx))) if stroke else 0
            if rx > 0.5:
                draw.rounded_rectangle([x, y, x + rw, y + rh], radius=rx, fill=fill, outline=stroke, width=sw)
            else:
                draw.rectangle([x, y, x + rw, y + rh], fill=fill, outline=stroke, width=sw)
        elif tag == "polygon":
            pts_raw = elem.attrib.get("points", "")
            nums = [float(v) for v in _NUM_RE.findall(pts_raw)]
            if len(nums) >= 6:
                pts = [(ox + nums[i] * sx, oy + nums[i + 1] * sy) for i in range(0, len(nums) - 1, 2)]
                fill = _parse_color(elem.attrib.get("fill"))
                stroke = _parse_color(elem.attrib.get("stroke"))
                sw = max(1, int(round(float(elem.attrib.get("stroke-width", 1)) * sx))) if stroke else 0
                draw.polygon(pts, fill=fill, outline=stroke, width=sw)
        elif tag == "circle":
            cx = ox + float(elem.attrib.get("cx", 0)) * sx
            cy = oy + float(elem.attrib.get("cy", 0)) * sy
            r = float(elem.attrib.get("r", 0)) * sx
            fill = _parse_color(elem.attrib.get("fill"))
            stroke = _parse_color(elem.attrib.get("stroke"))
            sw = max(1, int(round(float(elem.attrib.get("stroke-width", 1)) * sx))) if stroke else 0
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill, outline=stroke, width=sw)
        elif tag == "line":
            x1 = ox + float(elem.attrib.get("x1", 0)) * sx
            y1 = oy + float(elem.attrib.get("y1", 0)) * sy
            x2 = ox + float(elem.attrib.get("x2", 0)) * sx
            y2 = oy + float(elem.attrib.get("y2", 0)) * sy
            stroke = _parse_color(elem.attrib.get("stroke"))
            if stroke:
                sw = max(1, int(round(float(elem.attrib.get("stroke-width", 1)) * sx)))
                draw.line([(x1, y1), (x2, y2)], fill=stroke, width=sw)
                if "marker-end" in elem.attrib:
                    import math

                    ang = math.atan2(y2 - y1, x2 - x1)
                    ah = 7.0 * sx
                    p1 = (x2 - ah * math.cos(ang - 0.42), y2 - ah * math.sin(ang - 0.42))
                    p2 = (x2 - ah * math.cos(ang + 0.42), y2 - ah * math.sin(ang + 0.42))
                    draw.polygon([(x2, y2), p1, p2], fill=stroke)
        elif tag == "path":
            stroke = _parse_color(elem.attrib.get("stroke"))
            d = elem.attrib.get("d", "")
            if stroke and d:
                sw = max(1, int(round(float(elem.attrib.get("stroke-width", 1.2)) * sx)))
                nums = [float(v) for v in _NUM_RE.findall(d)]
                pts: list[tuple[float, float]] = []
                if "C" in d and len(nums) >= 8:
                    x0, y0, c1x, c1y, c2x, c2y, x3, y3 = nums[:8]
                    for step in range(21):
                        t = step / 20.0
                        mt = 1.0 - t
                        px = mt**3 * x0 + 3 * mt**2 * t * c1x + 3 * mt * t**2 * c2x + t**3 * x3
                        py = mt**3 * y0 + 3 * mt**2 * t * c1y + 3 * mt * t**2 * c2y + t**3 * y3
                        pts.append((ox + px * sx, oy + py * sy))
                    draw.line(pts, fill=stroke, width=sw)
                elif len(nums) >= 4:
                    pts = [(ox + nums[i] * sx, oy + nums[i + 1] * sy) for i in range(0, len(nums) - 1, 2)]
                    draw.line(pts, fill=stroke, width=sw)
                if "marker-end" in elem.attrib and len(pts) >= 2:
                    import math

                    x1, y1 = pts[-2]
                    x2, y2 = pts[-1]
                    ang = math.atan2(y2 - y1, x2 - x1)
                    ah = 7.0 * sx
                    p1 = (x2 - ah * math.cos(ang - 0.42), y2 - ah * math.sin(ang - 0.42))
                    p2 = (x2 - ah * math.cos(ang + 0.42), y2 - ah * math.sin(ang + 0.42))
                    draw.polygon([(x2, y2), p1, p2], fill=stroke)
        elif tag == "text":
            txt = "".join(elem.itertext()).strip()
            if txt:
                x = ox + float(elem.attrib.get("x", 0)) * sx
                y = oy + float(elem.attrib.get("y", 0)) * sy
                fill = _parse_color(elem.attrib.get("fill")) or (15, 23, 42, 255)
                fs = float(_NUM_RE.findall(elem.attrib.get("font-size", "11"))[0]) * sy
                font = get_font(fs)
                anchor = elem.attrib.get("text-anchor", "start")
                pil_anchor = "ms" if anchor == "middle" else ("rs" if anchor == "end" else "ls")
                draw.text((x, y), txt, fill=fill, font=font, anchor=pil_anchor)

        for child in elem:
            walk(child, ox, oy, sx, sy)

    walk(root, 0.0, 0.0, eff_scale, eff_scale)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def svg_to_png_bytes(svg: str, *, scale: float = 2.0) -> bytes:
    """Converts a ModelViz SVG string to PNG bytes.

    Prefers ``cairosvg`` when installed; falls back to the built-in Pillow renderer.
    """
    try:
        import cairosvg  # type: ignore[import-not-found]

        return bytes(cairosvg.svg2png(bytestring=svg.encode("utf-8"), scale=scale))
    except ImportError:
        return _render_with_pillow(svg, scale=scale)
