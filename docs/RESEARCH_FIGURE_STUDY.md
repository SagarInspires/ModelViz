# ModelViz 0.9.2 — Scientific Figure Intelligence Study

## Honest Corpus & Figure Analysis Status

We strictly separate **metadata retrieval**, **full-text XML caption parsing**, **image asset download**, and **manual visual inspection**.

| Stage | Count | Source / Note |
|---|---:|---|
| Unique OA paper metadata retrieved | **1,000** | OpenAlex API (deduplicated by DOI across 12 stratified disciplines) |
| Full-text JATS XML attempted | **122** | Europe PMC Open Access (`OPEN_ACCESS:y`) across 6 ML/imaging domains |
| Full-text JATS XML parsed | **65** | 50 fetch failures/timeouts; 7 returned XML without `<fig>` captions |
| Figure captions extracted (metadata) | **489** | Stored with `pmcid`, `doi`, `title`, `year`, `journal`, `source_url`, `license` |
| Multi-label category assignments | **659** | **Multi-label classification** — one caption may match multiple categories |
| External paper figure images downloaded | **0** | Zero copyrighted images copied or redistributed |
| External paper figures manually inspected | **0** | Automated caption classification is **not** manual visual inspection |

- **Manifests & Stats:** `research_corpus/manifest.json` · `research_corpus/corpus_stats.json` · `figure_analysis/epmc_figures_metadata.json` · `figure_analysis/figure_stats.json`

## 1. OpenAlex Corpus Distribution (1,000 Unique OA Papers)

| Discipline | Unique OA Papers |
|---|---:|
| Deep Learning | 109 |
| Software & Systems | 97 |
| Data Science & Statistics | 93 |
| AI & Machine Learning | 90 |
| Robotics & Autonomy | 87 |
| Physics & Applied Math | 84 |
| Computer Vision | 83 |
| Electrical Engineering | 80 |
| Biomedical Engineering | 79 |
| Signal Processing | 78 |
| Computational Biology | 74 |
| Natural Language Processing | 46 |
| **Total** | **1,000** |

- **OA status:** `green` (512), `diamond` (163), `hybrid` (120), `gold` (104), `bronze` (101).
- **Licenses:** `unspecified` (725), `cc-by` (217), `cc-by-nc-nd` (21), `other-oa` (19), `cc-by-nc` (9), `cc-by-nc-sa` (6), `public-domain` (3).

## 2. Europe PMC OA JATS XML Caption Breakdown (65 Papers, 489 Captions)

### By Query Domain
| Domain | Papers Parsed |
|---|---:|
| `u_net` | 14 |
| `cnn` | 14 |
| `gnn` | 12 |
| `transformer` | 11 |
| `signal_processing` | 8 |
| `multimodal` | 6 |
| **Total** | **65** |

### By Category (**Multi-label** — sums to 659 across 489 captions)
| Category | Caption Matches |
|---|---:|
| `other` | 152 |
| `chart_or_plot` | 142 |
| `architecture_overview` | 103 |
| `qualitative_image` | 101 |
| `cnn` | 59 |
| `data_pipeline` | 26 |
| `u_net` | 23 |
| `attention_fusion` | 22 |
| `transformer` | 17 |
| `gnn` | 7 |
| `multimodal` | 7 |
| **Total assignments** | **659** |

## 3. Implemented Scientific Visual Grammar
- **`style="atlas"`** (`crates/modelviz-render/src/atlas.rs`):
  - Isometric 3D tensor-volume slabs scaled by `log2(H)` and `log2(C)`.
  - Dedicated node-edge message-passing motif (`draw_gnn_glyph`) for `NodeCategory::Graph` layers.
  - Symmetric Ronneberger-style U-Net with L-shaped bottleneck connectors and dashed `copy & concat` arrows.
  - Stacked `Q`/`K`/`V` multi-head attention plates (`h=12`) with crisp ASCII math annotations.
  - Span-aware red residual skip arcs that compute peak height over **all intermediate slabs** between source and target (zero slab collisions).
  - Vector `+`/`||` junction glyphs (zero missing Unicode tofu in Pillow PNG exports).
- **`style="paper"`** (`crates/modelviz-render/src/paper.rs`): NeurIPS/ICML vertical orthogonal diagrams with pastel blocks, orthogonal residual skip rails, right-aligned italic stage labels, and centered serif captions.
- **Bipartite attention arcs** (`render_attention_arcs_svg` in `python/modelviz/analysis/attention.py`).
- **7 original scientific themes** in `python/modelviz/analysis/themes.py`.
- **Automated SVG quality evaluator** in `python/modelviz/analysis/quality.py` (separating `verified_checks`, `warnings`, and `requires_human_review`).

## 4. Retrieval Failure & License Audit (`0.9.3`)
Audited via `scripts/audit_figure_pipeline.py` → `figure_analysis/retrieval_failure_audit.json`:
- **Already parsed PMCIDs (skipped):** **65**
- **Non-parsed / newly probed PMCIDs:** **49**
- **Failure breakdown:** **`timeout`: 45**, **`parsed_ok`: 4** (**0** `invalid_xml`, **0** `missing_full_text`, **0** `no_figure_elements` in probed batch). The 0.9.2 failures were overwhelmingly transient Europe PMC network timeouts under 8s per-request limits, not malformed XML.
- **Search API license metadata:** **`unspecified`: 100/100** returned records — confirming why zero external figures were downloaded or treated as freely reusable.
- **Manual visual inspection:** see [MANUAL_FIGURE_ANALYSIS.md](MANUAL_FIGURE_ANALYSIS.md) (**2** external seminal Transformer figures from user-uploaded `1706.03762v7.pdf` + **7** internal ModelViz Atlas renders).

## 5. Limitations
- Europe PMC search API returned `unspecified` license metadata across 100/100 records, so no external figure images were downloaded.
- PyTorch FX tracing fallback for dynamic multimodal models (e.g., `torch.zeros(...)` inside `forward`) can serialize parallel branches into a linear hierarchy; see [MANUAL_FIGURE_ANALYSIS.md](MANUAL_FIGURE_ANALYSIS.md).
- Raw expanded `torchvision` ResNet-18/50/MobileNetV2/VGG-16 graphs in Atlas mode remain wide (`quality=65`); use stage overview collapse (`overview.py`) for single-column publication figures.
