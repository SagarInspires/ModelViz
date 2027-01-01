# Changelog

## 0.9.20 (Local Beta Candidate — committed locally, not pushed)
- Bumped authoritative version to `0.9.20` (`pyproject.toml`, `modelviz.__version__`, `test_cli_doctor.py`).
- Added adversarial semantic-edge tests (`x + x`, independent multi-branch accumulation `a(x)+b(x)+c(x)`).
- Built and clean-installed `modelviz-0.9.20-py3-none-win_amd64.whl` in an isolated zero-dependency venv.

## 0.9.19 (Local Semantic Edge Integrity — not pushed/tagged)
- Replaced longer-span `residual_skip` heuristic in `torch_export` with genuine diamond-bypass ancestor proof (`a0 in ancestors[a1]`) + explicit positional/token-type embedding separation (`positional_embedding_add` stays `data_flow`).
- Changed default `residual_skip` label in `crates/modelviz-render/src/atlas.rs` from `"identity"` to `"skip"`.
- Audited all **37/37** `aten.add.Tensor` occurrences across 5 real Hugging Face Transformers: **20 `verified_residual`** (exactly 4/model = 2 layers × [Attn + FFN]), **5 `positional_embedding_add`**, **12 `unclassified`**.
- **80/80 Python tests + 7/7 Rust tests + Clippy 0 warnings.**

## 0.9.17 (Local `torch.export` Extraction Engine — not pushed/tagged)
- Added Stage-2 `torch.export.export` extraction path in `python/modelviz/adapters/pytorch.py` (`static_fx` → `torch_export` → `module_hierarchy_fallback`).
- Preserves real ATen dependencies, `nn_module_stack` grouping, lifted parameter deduplication, binary residual-add classification, and fused `scaled_dot_product_attention` (zero fabricated Q/K/V nodes).
- Upgraded all **5/5** real Hugging Face `transformers 5.27.1` models (`BertModel`, `BertForSequenceClassification`, `ViTModel`, `ViTForImageClassification`, `DistilBertModel`) from `module_hierarchy_fallback` to **`torch_export`** with **exact parameters, 72–84 nodes, 0 unresolved edges, and deterministic valid XML SVGs**.

## 0.9.16 (Local GNN Semantic Extraction — not pushed/tagged)
- Added zero-import PyTorch Geometric operator recognition (`GCNConv`, `GATConv`, `SAGEConv`) in `python/modelviz/adapters/pytorch.py` mapped to existing Rust `op_type="message_passing"` / `NodeCategory::Graph`.
- Verified real `GCN`, `GAT` (concat & avg heads), and `GraphSAGE` render with the cyan node-edge message-passing motif and exact parameters (`808`, `884`, `1,576`).
- Completed `torch.export.export` feasibility study on all 5 real Hugging Face `transformers 5.27.1` models (**5/5 EXPORT OK**, 109–127 ATen nodes); documented in `docs/TRANSFORMERS_EXTRACTION_DESIGN.md`.

## 0.9.15 (Local Real Ecosystem Validation — not pushed/tagged)
- Validated 3 real PyTorch Geometric models (`GCNConv`, `GATConv` concat & avg heads, `SAGEConv`) in an isolated `torch 2.6.0+cpu` + `torch_geometric 2.8.1` venv: **3/3 exact parameter counts** (`808`, `884`, `1,576`), deterministic valid XML SVGs, honest `module_hierarchy_fallback` (**PARTIALLY VERIFIED**).
- Documented exact `torch.fx.symbolic_trace` failure causes on all 5 real Hugging Face `transformers 5.27.1` models (`BertModel`, `ViTModel`, `DistilBertModel` → `'Proxy' object does not support item assignment`; `BertForSequenceClassification` → `co_varnames is too small`; `ViTForImageClassification` → `Proxy object cannot be iterated`).

## 0.9.13 (Local Release Candidate Audit — not pushed/tagged)
- Verified repeated `get_attr` parameter references are deduplicated via storage key (`test_repeated_get_attr_not_double_counted`).
- Completed final Rust (`cargo test` + `clippy -D warnings`) and Python full-suite regression audit.

## 0.9.12 (Local Architecture Fidelity Audit — not pushed/tagged)
- Caught and fixed missing bare `nn.Parameter` `get_attr` accounting in `python/modelviz/adapters/pytorch.py` (`ViT-B/16`: `class_token` + `encoder.pos_embedding`, `-152,064` params).
- Achieved **7/7 exact parameter reconciliation** across real `torchvision` models (`resnet18`, `resnet50`, `vgg16`, `mobilenet_v2`, `efficientnet_b0`, `vit_b_16`, `deeplabv3_resnet50`), all deterministic with zero Rust IR errors/cycles.
- Visually inspected rendered Atlas overview PNGs for `efficientnet_b0`, `vit_b_16`, and `deeplabv3_resnet50`.

## 0.9.9 (Local RC Preparation — not pushed/tagged)
- Added structured GitHub beta feedback issue template (`.github/ISSUE_TEMPLATE/beta_feedback.md`).
- Updated `docs/RELEASE_READINESS.md` with exact `0.9.8` Windows wheel evidence and honest platform matrix.

## 0.9.8 (Local Windows RC Verified — not pushed/tagged)
- Unified authoritative version at `0.9.8` (`pyproject.toml`, `modelviz.__version__`, `test_cli_doctor.py`).
- Hardened `setup.py` `detect_binary_os_and_arch()` to explicitly detect and reject fat/universal Mach-O (`0xcafebabe`) and unknown/truncated architectures.
- Verified clean zero-dependency wheel install of `modelviz-0.9.8-py3-none-win_amd64.whl` (`389,397 B`), `doctor`, and real SVG rendering (`2,308 B`).
- Python: **70 passed**, Rust: **7 passed**, Clippy: **0 warnings**.

## 0.9.7
- Added executable magic-byte + CPU architecture guard to `setup.py`.
- Tightened `.github/workflows/release-wheels.yml` with `MODELVIZ_PLAT_TAG`, exclusive binary assertion, glibc/Mach-O ABI inspection, and clean-venv SVG smoke tests on all 3 CI platforms.
- Added `docs/BETA_TESTING.md` with reproducible beta validation template.

## 0.9.6
- Removed stale legacy `python/modelviz/_bin/modelviz.exe` and cached `build/`.
- Added `setup.py` (`ModelVizBdistWheel`) emitting platform-specific wheel tags (`py3-none-win_amd64`, never `py3-none-any`).

## 0.9.5
- Fixed inferred U-Net Atlas layout to never invent positional `copy & concat` skip arrows.
- Routed non-adjacent multimodal/fan-out/fan-in edges as staggered curved cubic Bézier arcs with dashed `unresolved` styling.
- Added public API export & `doctor` smoke tests (`test_v095_layout_and_api.py`).

## 0.9.4
- Fixed `module_hierarchy_fallback` in `pytorch.py` so parallel branches are never serialized.
- Filtered `MultiheadAttention` tuple-unpack `getitem` nodes and fixed binary `add` main-path vs `residual_skip` classification.
- Added conservative spatial-progression inference for U-Net and family-aware subtitles in `atlas.rs`.
- Separated `svg_validity`, `layout_quality`, `label_readability`, and `graph_fidelity` in `quality.py`.

## 0.9.0–0.9.3
- Implemented `style="atlas"` (`atlas.rs`) with isometric 3D tensor-volume slabs, symmetric U-Net, stacked MHA plates, vector `+`/`||` junctions, GNN message-passing glyph, and span-aware residual arc routing.
- Built 1,000-paper DOI-deduplicated OpenAlex OA metadata corpus, 65 parsed Europe PMC JATS XML full texts (489 captions / 659 multi-label assignments), retrieval failure audit (`45 timeout`, `4 parsed_ok`), and manual inspection of `1706.03762v7` Figures 1 & 2 (`docs/MANUAL_FIGURE_ANALYSIS.md`).
