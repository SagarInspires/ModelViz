# ModelViz Compatibility Matrix

| Framework / Model Family | Architecture SVG | HTML Explorer | Activations | Attention | Saliency / IG | Status |
|---|---|---|---|---|---|---|
| PyTorch CNN / ResNet / MobileNet | Yes (`static_fx`) | Yes | Yes (top-variance) | N/A | Yes (CPU) | **Verified** |
| PyTorch U-Net (symmetric layout) | Yes (`static_fx`) | Yes | Yes (top-variance) | N/A | Yes (CPU) | **Verified** |
| PyTorch Transformer (`nn.MultiheadAttention`) | Yes (`static_fx`) | Yes | Yes | Yes (real weights + entropy) | Yes (4D NCHW) | **Verified** |
| PyTorch LSTM / GRU / dynamic control flow | Partial (`module_hierarchy_fallback`) | Yes | Optional | N/A | N/A | **Partial (honestly flagged `runtime_dependent`)** |
| PyTorch SDPA / FlashAttention | Yes (`static_fx`) | Yes | Yes | No | N/A | **Attention not yet instrumented** |
| scikit-learn Pipelines & Ensembles | Yes (`introspection`) | Yes | N/A | N/A | N/A | **Verified** |
| ONNX (`.onnx` / `ModelProto`) | Yes (`onnx_proto`) | Yes | N/A | N/A | N/A | **Verified (static, `load_external_data=False`)** |
| Pickle checkpoints (`.pt` / `.pth` / `.pkl`) | Refused | Refused | Refused | Refused | Refused | **Blocked by design (magic-byte + extension)** |

## Tested Environments
- **Windows 11 (`x86_64`):** Python `3.13.17`, Rust `1.101.0`, PyTorch `2.16.0+cpu`, scikit-learn `1.10.0`, ONNX `1.24.0` — **all 41 tests (7 Rust + 34 Python) passed**.
- **Linux `x86_64` / macOS `ARM64` / macOS `x86_64`:** CI workflow configured in `.github/workflows/release-wheels.yml`; live execution pending CI run.
