# ModelViz 0.9.3 — Manual Scientific Figure Analysis

## Honest Inspection Scope

- **External paper figures manually inspected:** **2** (from **1** seminal paper provided directly by the user: Vaswani et al., *Attention Is All You Need*, `arXiv:1706.03762v7`, pp. 3–4, Figures 1 and 2).
- **Europe PMC OA external images downloaded/inspected:** **0** — our audit (`figure_analysis/retrieval_failure_audit.json`) confirmed **100/100** search-API results returned `license: unspecified`, so per ModelViz's conservative copyright policy no external images were downloaded or treated as freely reusable.
- **ModelViz Atlas renders manually inspected (separate from external papers):** **7** (`resnet_atlas.png`, `unet_atlas.png`, `transformer_atlas.png`, `gnn_atlas.png`, `unet_rep_atlas.png`, `transformer_rep_atlas.png`, `multimodal_rep_atlas.png`).

> Automated caption classification (489 captions / 659 multi-label assignments across 65 Europe PMC papers) is **not** counted as manual visual inspection.

---

## Structured Manual Observations — External Figures

### External Figure 1 — Transformer Model Architecture (`1706.03762v7`, p. 3, Fig. 1)
| Dimension | Observation | Classification |
|---|---|---|
| Figure category | Encoder–decoder neural architecture diagram | Observed convention |
| Number of panels | 1 unified diagram with 2 parallel vertical towers | Architecture-specific |
| Overall composition | Bottom-to-top vertical flow with central cross-attention bridge | Repeated convention (NLP) |
| Reading direction | Bottom → top (Inputs/Outputs at base, Probabilities at apex) | Architecture-specific |
| Visual hierarchy | Heavy rounded outer frames group `N×` repeating blocks; inner ops pastel-shaded | Observed convention |
| Module arrangement | Stacked sub-layers (`MHA`, `Add & Norm`, `FFN`) with fixed uniform width | Observed convention |
| Connector & arrow styles | Solid thin black orthogonal arrows with crisp filled arrowheads | Repeated convention |
| Skip-connection presentation | Orthogonal side rails originating before each sub-layer, looping cleanly outside | Observed convention |
| Grouping & containment | Large rounded light-gray rectangles enclosing `N×` repeated layers | Repeated convention |
| Typography hierarchy | Bold serif caption below; sans-serif block labels; italic math (`N×`) | Observed convention |
| Mathematical notation | Sine-wave circle glyph for Positional Encoding; `⊕` addition circle | Architecture-specific |
| Color usage | Restrained pastel palette — orange (attention), cyan (FFN), yellow (norm), pink (embedding) | Subjective design choice |
| Legends & annotations | No separate legend box; semantic meaning carried by inline labels | Observed convention |
| Tensor & dimension labels | Omitted inside blocks; `d_model = 512` moved to body prose | Subjective design choice |
| White-space distribution | Generous symmetric side margins around centered `N×` towers | Observed convention |
| Readability problems | None at column width; clean separation of encoder vs decoder | Observed |
| Key takeaway for ModelViz | Orthogonal side rails + explicit `N×` container framing avoid spaghetti arcs | Adopted in `paper.rs` |

### External Figure 2 — Scaled Dot-Product & Multi-Head Attention (`1706.03762v7`, p. 4, Fig. 2)
| Dimension | Observation | Classification |
|---|---|---|
| Figure category | Dual-panel attention mechanism detail figure | Architecture-specific |
| Number of panels | 2 side-by-side panels (`Scaled Dot-Product` left, `Multi-Head` right) | Observed convention |
| Overall composition | Bottom-to-top vertical flow inside each panel | Observed convention |
| Reading direction | Bottom → top (`Q, K, V` inputs at bottom, output/Linear at top) | Architecture-specific |
| Visual hierarchy | Stacked offset rectangles explicitly encode multiplicity `h` | Architecture-specific |
| Module arrangement | Linear projections fanned into stacked parallel attention plates, then `Concat → Linear` | Architecture-specific |
| Connector & arrow styles | Thin black arrows with crisp triangular tips; parallel vertical entry stems | Repeated convention |
| Skip-connection presentation | Direct `V` bypass line running cleanly up the right side of `Scale`/`Mask`/`SoftMax` | Observed convention |
| Grouping & containment | Implicit panel titles centered above each panel | Observed convention |
| Typography hierarchy | Bold serif titles above; sans-serif op names inside blocks | Observed convention |
| Mathematical notation | Explicit `Q`, `K`, `V`, `h`; equation `(1)` typeset separately below caption | Observed convention |
| Color usage | Pastel lavender/yellow/pink/gray with crisp black outlines | Subjective design choice |
| Legends & annotations | Direct inline label `h` with brace indicating stack depth | Observed convention |
| Tensor & dimension labels | Symbolic (`Q, K, V, h`); concrete dimensions kept in prose | Observed convention |
| White-space distribution | Generous whitespace between left and right panels | Observed convention |
| Readability problems | None; immediately legible at half-column width | Observed |
| Key takeaway for ModelViz | Stacked offset plates + bottom `Q, K, V` entry stems communicate multi-head attention immediately | Adopted in `atlas.rs` (`draw_mha_stack`) |

---

## Visual Inspection of ModelViz 0.9.3 Atlas Renders (Internal QA)

| Render | Source | Quality Score | Observed Defects / Strengths |
|---|---|---:|---|
| `resnet_atlas.png` | Built-in IR | — | Clean 3D slabs; `identity` and `1×1 proj` red arcs clear all intermediate slabs with zero overlap. |
| `unet_atlas.png` | Built-in IR | — | Symmetric encoder–decoder 3D slabs with L-shaped bottleneck connectors and dashed `copy & concat` arrows. |
| `transformer_atlas.png` | Built-in IR | — | Stacked `h=12` MHA plate with `Q, K, V` stems; both `residual` red arcs clear all intermediate slabs cleanly. |
| `gnn_atlas.png` | Built-in IR (`GAT-MPNN`) | **100** | Crisp cyan node-edge message-passing motif distinguishes GNN layers from CNN slabs. Minor polish: subtitle still reads `3D tensor volume height...`. |
| `unet_rep_atlas.png` | PyTorch FX (`RepUNet`) | **80** | Flat 19-node horizontal strip (FX trace lacks `encoder`/`bottleneck`/`decoder` group tags). `||` concat junctions render crisply. |
| `transformer_rep_atlas.png` | PyTorch FX (`RepTransformer`) | **100** | Real `nn.MultiheadAttention` renders stacked `h=4` plate; two minor adapter artifacts visible: `getitem` tuple-unpack nodes rendered as cuboids and a redundant red `identity` arc on `ffn.2 → add`. |
| `multimodal_rep_atlas.png` | PyTorch fallback (`RepMultimodal`) | **100** | **Important limitation:** `torch.zeros(...)` broke FX tracing, causing a serial 5-node hierarchy (`img_enc → txt_enc → fusion`) instead of parallel modality branches. |
