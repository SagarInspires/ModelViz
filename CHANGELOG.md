# Changelog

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
