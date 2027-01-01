# ModelViz

**Architecture-aware, publication-grade visualization for ML/DL models — powered by a typesafe Rust core.**

- **Rust Core (`#![forbid(unsafe_code)]`, zero external dependencies):** Universal Model IR, validation, $O(N+E)$ layered & symmetric U-Net layout, SVG & offline interactive HTML rendering.
- **Python API & Adapters:** PyTorch (`torch.fx`, activations, attention heatmaps, saliency, Integrated Gradients, FLOPs = 2×MACs), scikit-learn pipelines/ensembles, and static ONNX.
- **Export Formats:** **SVG** (primary vector), **PNG** (`report.save("model.png")` via optional `cairosvg` or built-in Pillow renderer), **interactive HTML** (offline, strict CSP), and **JSON IR**.

## Quick Install

### Google Colab / Linux `x86_64` (Zero Rust needed)
```python
!pip install --no-cache-dir \
  https://github.com/SagarInspires/ModelViz/releases/download/v0.8.2/modelviz-0.8.2-py3-none-manylinux_2_17_x86_64.whl
```

### Quickstart
```python
import torch
import torch.nn as nn
import modelviz

model = nn.Sequential(
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Linear(64, 10),
)

result = modelviz.draw(model, input_data=torch.randn(1, 128), style="scientific")
result.save("mlp.svg")
result.save("mlp.png")
result.save("mlp.html")
```

### Complete Deep Visualization Report
```python
report = modelviz.visualize(model, input_data=x, style="scientific")
report.save("model_report/")
```

## Diagnostics & Verification
```bash
python -m modelviz doctor
```

## Documentation
- [Getting Started](GETTING_STARTED.md)
- [Installation Guide](INSTALL.md)
- [Security Policy](SECURITY.md) & [Threat Model](docs/THREAT_MODEL.md)
- [Compatibility Matrix](docs/COMPATIBILITY_MATRIX.md)
- [Real-Model Validation Evidence](docs/VALIDATION_EVIDENCE_086.md)
- [Coverage Audit (0.8.7)](docs/COVERAGE_AUDIT_087.md)

## Known Limitations
- Attention capture currently instruments `nn.MultiheadAttention` (not fused SDPA / FlashAttention).
- FLOPs use `2 × MACs` for `Conv2d`, `ConvTranspose2d`, and `Linear` (excluding bias, norm, pooling, and activations).
- Pickle checkpoints (`.pt`/`.pth`/`.pkl`) are refused by path and magic bytes; load weights safely via `safetensors` or `torch.load(..., weights_only=True, map_location="cpu")`.
