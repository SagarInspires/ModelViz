# ModelViz 0.8.6 — Independent Real-Model Validation Evidence

- **Platform:** Windows-11-10.0.26300-SP0
- **Python:** 3.13.17 · **PyTorch:** 2.16.0+cpu · **torchvision:** 0.29.2+cpu

| Model | Library | Status | Input → Output | Native / Extracted Params | Raw (N/E) | Overview (N/E) | Extract ms | Render ms | SVG Bytes | Est. FLOPs (2×MACs) |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| **ResNet-18** | torchvision 0.29.2+cpu | **VERIFIED** | `(1, 3, 224, 224)` → `(1, 1000)` | 11,689,512 / 11,689,512 | 71/78 | 8/8 | 43.9 | 54.6 | 12,865 | 3,628,146,688 |
| **ResNet-50** | torchvision 0.29.2+cpu | **VERIFIED** | `(1, 3, 224, 224)` → `(1, 1000)` | 25,557,032 / 25,557,032 | 177/192 | 6/5 | 92.6 | 44.4 | 11,031 | 8,178,368,512 |
| **VGG-16** | torchvision 0.29.2+cpu | **VERIFIED** | `(1, 3, 224, 224)` → `(1, 1000)` | 138,357,544 / 138,357,544 | 42/41 | 4/3 | 120.7 | 48.3 | 8,697 | 30,940,528,640 |
| **MobileNetV2** | torchvision 0.29.2+cpu | **VERIFIED** | `(1, 3, 224, 224)` → `(1, 1000)` | 3,504,872 / 3,504,872 | 155/164 | 4/3 | 63.0 | 44.6 | 8,565 | 601,548,544 |
| **RandomForest** | scikit-learn | **VERIFIED** | `(N, 6)` → `(N,)` | — | 7/9 | 7/9 | 0.2 | 46.2 | 12,126 | — |
| **GradientBoosting** | scikit-learn | **VERIFIED** | `(N, 6)` → `(N,)` | — | 3/2 | 3/2 | 0.0 | 42.1 | 7,052 | — |
| **LogisticRegression** | scikit-learn | **VERIFIED** | `(N, 6)` → `(N,)` | — | 3/2 | 3/2 | 0.1 | 38.9 | 7,020 | — |
| **SVC** | scikit-learn | **VERIFIED** | `(N, 6)` → `(N,)` | — | 3/2 | 3/2 | 0.0 | 40.4 | 6,960 | — |

## Optional Libraries Not Installed Locally
- `transformers` (Hugging Face BERT / ViT): skipped in this local environment.
- `torch_geometric` (PyG GCN / GAT): skipped in this local environment.
