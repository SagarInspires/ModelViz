# ModelViz 0.9.20 — External Researcher Beta Guide

**ModelViz** is a typesafe ML/DL visualization library combining Python framework adapters (`torch.fx`, `torch.export`, `scikit-learn`, `onnx`) with a zero-dependency pure-Rust SVG/HTML rendering engine.

> **Version:** `0.9.20` · **Commit:** `2661e06` · **Core dependencies:** zero mandatory ML frameworks.

## 1. Supported Platforms & Tested Versions

| Platform | Wheel Tag | Status |
|---|---|---|
| Windows x86_64 | `py3-none-win_amd64` | **VERIFIED** locally (`modelviz-0.9.20-py3-none-win_amd64.whl`, `397,215 B`, PE `x86_64`) |
| Linux x86_64 | `py3-none-manylinux_2_17_x86_64` | **CI configured** (fail-closed ELF64/X86-64/GLIBC<=2.17 checks in `release-wheels.yml`) |
| macOS ARM64 | `py3-none-macosx_11_0_arm64` | **CI configured** (fail-closed thin `arm64` Mach-O check via `lipo`) |
| macOS x86_64 | — | **NOT TARGETED** |

**Exact locally tested framework versions:**
- Python `3.13.17` (requires `>=3.10`)
- PyTorch `2.16.0+cpu` / `torchvision 0.29.2+cpu`
- Hugging Face `transformers 5.27.1` (with `torch 2.16.0+cpu`)
- PyTorch Geometric `2.8.1` (tested in isolated `torch 2.6.0+cpu` venv — note upstream `torch.jit.script` removal breaks PyG `2.8.1` import on `torch 2.16.0+cpu`)
- `scikit-learn 1.10.0`, `onnx 1.24.0`, `Pillow 13.0.0`

## 2. Clean Installation

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

# Core engine (zero mandatory heavy deps)
pip install <path-or-url-to-modelviz-0.9.20-wheel>

# Optional framework extras (install only what you need)
pip install "torch>=2.1" "torchvision>=0.16"
pip install "transformers>=4.36"
pip install "torch_geometric>=2.4"   # use torch<2.16 until upstream PyG updates torch.jit.script usage
pip install "Pillow>=10.0"           # PNG export
```

Verify installation and Rust backend discovery:
```bash
python -m modelviz --version
python -m modelviz doctor --json
```
Confirm `modelviz_version` is `"0.9.20"`, `rust_backend.available` is `true`, and `compatible` is `true`.

## 3. First Visualization Example

```python
import torch
import torchvision.models as models
import modelviz

model = models.resnet18(weights=None).eval()
x = torch.randn(1, 3, 224, 224)

# Architecture diagram (Atlas research-paper style)
report = modelviz.draw(model, input_data=x, style="atlas")
report.save("resnet18_atlas.svg")

# Full multi-panel research report
full = modelviz.visualize(model, input_data=x, style="scientific")
full.save("resnet18_report")
```

## 4. Reproducible Validation Gallery
All validated models use **random initialization (`weights=None`) — no pretrained checkpoints**:
- **7/7 `torchvision` (`VERIFIED`, `static_fx`):** `resnet18`, `resnet50`, `vgg16`, `mobilenet_v2`, `efficientnet_b0`, `vit_b_16`, `deeplabv3_resnet50` — exact parameter counts, 0 IR errors/cycles, deterministic.
- **5/5 Hugging Face `transformers 5.27.1` (`VERIFIED`, `torch_export`):** `BertModel`, `BertForSequenceClassification`, `ViTModel`, `ViTForImageClassification`, `DistilBertModel` — exact node/edge/parameter accounting, fused SDPA, 20 `verified_residual` / 5 `positional_embedding_add` / 12 `unclassified`.
- **3/3 `torch_geometric 2.8.1` (`PARTIALLY VERIFIED`, `module_hierarchy_fallback`):** `GCNConv`, `GATConv` (concat & avg heads), `SAGEConv` — exact parameters, cyan message-passing motifs, honest `unresolved` arcs.
- Scripts: `scripts/validate_v0912_real_corpus.py`, `scripts/validate_v0914_ecosystem.py`, `scripts/validate_v0915_pyg.py`, `scripts/audit_v0918_export_integrity.py`, `scripts/audit_v0919_add_semantics.py`.

## 5. Honest Limitations
- **FLOPs** are partial `2 × MACs` estimates (`Conv2d`, `ConvTranspose2d`, `Linear` only); excludes bias, norm, pooling, activations, and attention kernels.
- **Residual classification** on `torch_export` requires diamond-bypass ancestor proof; 12/37 additions across the 5 HF Transformers remain `unclassified` ordinary `data_flow`.
- **GNNs** render semantic cyan message-passing motifs, but PyG `forward()` currently uses `module_hierarchy_fallback` (`unresolved` arcs).
- **Dynamic `forward()` control flow** falls back honestly to `unresolved` curved arcs rather than inventing sequential edges.

## 6. Submitting Beta Feedback
Use GitHub issue templates:
- `.github/ISSUE_TEMPLATE/beta_feedback.md` — general beta report
- `.github/ISSUE_TEMPLATE/topology_bug.md` — incorrect edges, missing ops, residual/attention/GNN defects

Never upload confidential model weights.

## 7. Beta Quality Metrics We Track
- Clean installation success rate
- Successful extraction rate (`static_fx` / `torch_export` / `module_hierarchy_fallback`)
- Exact parameter reconciliation rate
- Source-to-IR dependency preservation
- Incorrect/missing edge reports
- Visual readability & time to first visualization
