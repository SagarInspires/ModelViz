# ModelViz Scientific Design System (0.9.0)

Original, reusable visual grammar engineered for scholarly ML/DL figures (IEEE / ACM / NeurIPS / CVPR / Nature-inspired — **not** official publisher templates).

## Rendering Modes

| Style | Direction | Primary Visual Grammar | Best For |
|---|---|---|---|
| `atlas` | Left→Right (U-Net symmetric) | **3D isometric tensor-volume slabs** (height `~log2(H)`, width `~log2(C)`), **stacked Q/K/V multi-head plates**, vector `+`/`||` junctions | CVPR / NeurIPS / U-Net / ViT papers |
| `paper` | Bottom→Top | Pastel NeurIPS blocks, crisp `#111827` borders, orthogonal left residual rails, right-aligned italic stage labels | Vaswani Fig. 1-style Transformer / ResNet blocks |
| `scientific` | Left→Right | Clean restrained vector graph with KPI header and stage boxes | Technical appendices & reports |
| `technical` | Left→Right | Blueprint dot grid with explicit shapes, params & ops | Engineering & debugging |
| `modern` | Left→Right | Dark slate canvas with depth-offset feature-map blocks | Slides & web explorers |

## Original Publication Themes (`python/modelviz/analysis/themes.py`)
- `nature_scientific` · `ieee_technical` · `acm_research` · `springer_academic` · `minimal_scientific` · `monochrome_publication` (print-safe) · `high_contrast` (Okabe-Ito colorblind-aware)

## Automated Quality Evaluator (`python/modelviz/analysis/quality.py`)
Every SVG can be scored via `evaluate_svg_quality(svg)` checking:
- XML validity
- `viewBox` aspect ratio (warns outside `[0.25, 4.5]`)
- Minimum font readability (`>= 8.5px`)
- Label presence, `Figure ...` caption, and canvas width (`<= 3200px`)
