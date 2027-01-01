# Getting Started with ModelViz

> **What do I provide to ModelViz to get my first visualization?**

ModelViz accepts **three input modes** directly:

1. **A PyTorch `nn.Module`** (with or without loaded weights, plus optional CPU `input_data` tensor).
2. **A scikit-learn estimator or `Pipeline`** (fitted recommended so tree depths and leaf counts appear).
3. **An ONNX model file path (`"model.onnx"`) or `onnx.ModelProto`**.

---

## 1. Inspect First (Recommended)

Before rendering, ask ModelViz what your model supports and what inputs are required:

```python
import modelviz

info = modelviz.inspect(model)
print(info.summary())
```

---

## 2. PyTorch CNN (Fastest First Run)

```python
import torch
import torch.nn as nn
import modelviz

model = nn.Sequential(
    nn.Conv2d(3, 16, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3, padding=1),
    nn.ReLU(),
    nn.AdaptiveAvgPool2d(1),
    nn.Flatten(),
    nn.Linear(32, 10),
)

x = torch.randn(1, 3, 128, 128)  # Replace with a real image for meaningful features
report = modelviz.visualize(model, input_data=x, style="modern")
report.save("my_cnn_report/")
```

Generated folder contents:
```
my_cnn_report/
├── 00_publication_plate.svg   # Multi-panel A/B/C... figure
├── 01_architecture.svg        # Rust-rendered architecture graph
├── 02_activations.svg         # Top-variance CPU feature maps + stats
├── 04_tensor_flow.svg         # Runtime tensor shape progression
├── 05_parameters.svg          # Parameter distribution (deduplicated)
├── 06_saliency.svg            # Input saliency (|∂score/∂x|)
├── manifest.json              # Exact inputs, generated/skipped figures, limitations
├── model_ir.json              # Reproducible Universal Model IR
├── validation.json            # Structural validation & coverage report
└── report.html                # Self-contained offline HTML report
```

---

## 3. Your Trained PyTorch U-Net / Custom Model

```python
import torch
import modelviz

model = MyUNet()
model.load_state_dict(torch.load("weights.pth", map_location="cpu"))
model.eval()

sample = torch.from_numpy(mri_slice).float()  # shape: (1, C, H, W) on CPU
report = modelviz.visualize(model, input_data=sample, style="scientific")
report.save("unet_report/")
```

---

## 4. Transformer (`nn.MultiheadAttention`)

```python
import torch
import modelviz

report = modelviz.visualize(
    transformer_model,
    input_data=torch.randn(1, 16, 64),
    style="scientific",
)
report.save("transformer_report/")
```

Includes `03_attention.svg` with real captured per-head attention weights and Shannon entropy.

> **Note:** Attention capture currently instruments `nn.MultiheadAttention`. Fused SDPA / FlashAttention kernels are not instrumented and will be reported honestly in `manifest.json`.

---

## 5. scikit-learn Pipeline

```python
import modelviz

report = modelviz.draw(trained_pipeline, style="technical")
report.save("pipeline.svg")
report.save("pipeline.html")
```

---

## 6. ONNX File

```python
import modelviz

report = modelviz.draw("model.onnx", style="scientific")
report.save("onnx_arch.svg")
report.save("onnx_arch.html")
```

---

## 7. Run the Included Demos

```powershell
python python/examples/demo_deep_viz.py
python python/benchmarks/validate_models.py
```
