# Real-World Model Validation (ModelViz 0.8.5)

Environment: **Windows 11 `x86_64`**, Python `3.13.17`, Rust `1.101.0`, PyTorch `2.16.0+cpu`, scikit-learn `1.10.0`, ONNX `1.24.0`.

## Validation Matrix

| Model | Framework | Status | Notes |
|---|---|---|---|
| ResNet-style (with projection shortcuts) | PyTorch `2.16.0+cpu` | **VERIFIED** | Exact params, valid SVG XML, residual shortcuts preserved |
| VGG-style CNN | PyTorch `2.16.0+cpu` | **VERIFIED** | Exact params, valid SVG XML |
| MobileNet-style inverted residual | PyTorch `2.16.0+cpu` | **VERIFIED** | Exact params (`1,968/1,968`), depthwise FLOPs verified |
| U-Net (skip concat + ConvTranspose2d) | PyTorch `2.16.0+cpu` | **VERIFIED** | Exact params, input-based `ConvTranspose2d` FLOPs verified |
| Transformer Encoder (`nn.MultiheadAttention`) | PyTorch `2.16.0+cpu` | **VERIFIED** | Exact params (`49,984/49,984`), real attention weights + entropy |
| Decoder-only Transformer | PyTorch `2.16.0+cpu` | **VERIFIED** | Exact params, valid SVG XML |
| LSTM / GRU | PyTorch `2.16.0+cpu` | **PARTIAL** | Honest `module_hierarchy_fallback` (`runtime_dependent`), exact params |
| SharedWeightMLP (reused module) | PyTorch `2.16.0+cpu` | **VERIFIED** | Storage-aware key `(storage_ptr, offset, shape, stride)`; params 1×, FLOPs 2× |
| sklearn Pipeline / ColumnTransformer / RF / GB / Voting / Stacking | scikit-learn `1.10.0` | **VERIFIED** | Introspection valid in Rust |
| ONNX (`Gemm+Relu`, `MultiInput`) | ONNX `1.24.0` | **VERIFIED** | Exact initializer counts, static `load_external_data=False` |
| `torchvision` ResNet-18 / ResNet-50 / VGG-16 / MobileNetV2 / EfficientNet-B0 | `torchvision` | **SKIPPED locally** | `torchvision` not installed locally; `test_linux_distribution.py` passes on Linux CI |
| PyG GCN / GAT | `torch_geometric` | **SKIPPED locally** | `torch_geometric` not installed locally |

## Parameter Storage Deduplication Semantics

`pytorch.py` now deduplicates parameter tensors by:
`(p.untyped_storage().data_ptr(), int(p.storage_offset()), tuple(p.shape), tuple(p.stride()))`

This avoids false collisions on views with different offsets/strides while still preventing double-counting of reused modules and tied weights.
