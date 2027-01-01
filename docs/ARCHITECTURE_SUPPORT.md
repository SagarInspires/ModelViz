# ModelViz — Architecture Support Matrix

Strict classification:
- **VERIFIED**: Actual external model tested, static topology extracted, exact parameter count reconciled, deterministic SVG validated.
- **PARTIALLY VERIFIED**: Actual external model runs, exact parameters reconciled, deterministic SVG rendered, but internal topology falls back to `module_hierarchy_fallback` (`unresolved` arcs — zero fabricated edges).
- **UNVERIFIED**: Not yet executed against an actual external model class.

| Model | Framework | Mode | Params | Status |
|---|---|---|---:|---|
| `ResNet-18` | `torchvision` | `static_fx` | 11,689,512 / 11,689,512 | **VERIFIED** |
| `ResNet-50` | `torchvision` | `static_fx` | 25,557,032 / 25,557,032 | **VERIFIED** |
| `VGG-16` | `torchvision` | `static_fx` | 138,357,544 / 138,357,544 | **VERIFIED** |
| `MobileNetV2` | `torchvision` | `static_fx` | 3,504,872 / 3,504,872 | **VERIFIED** |
| `EfficientNet-B0` | `torchvision` | `static_fx` | 5,288,548 / 5,288,548 | **VERIFIED** |
| `ViT-B/16` | `torchvision` | `static_fx` | 86,567,656 / 86,567,656 | **VERIFIED** |
| `DeepLabV3-ResNet50` | `torchvision` | `static_fx` | 39,638,869 / 39,638,869 | **VERIFIED** |
| `BertModel` | `transformers 5.27.1` | `torch_export` | 108,224 / 108,224 | **VERIFIED** (82 nodes, 0 unresolved, fused SDPA) |
| `BertForSequenceClassification` | `transformers 5.27.1` | `torch_export` | 108,354 / 108,354 | **VERIFIED** (84 nodes, 0 unresolved, fused SDPA) |
| `ViTModel` | `transformers 5.27.1` | `torch_export` | 121,600 / 121,600 | **VERIFIED** (79 nodes, 0 unresolved, fused SDPA) |
| `ViTForImageClassification` | `transformers 5.27.1` | `torch_export` | 117,700 / 117,700 | **VERIFIED** (78 nodes, 0 unresolved, fused SDPA) |
| `DistilBertModel` | `transformers 5.27.1` | `torch_export` | 103,936 / 103,936 | **VERIFIED** (72 nodes, 0 unresolved, fused SDPA) |
| `GCN` (`GCNConv` ×2) | `torch_geometric 2.8.1` (`torch 2.6.0+cpu`) | `module_hierarchy_fallback` | 808 / 808 | **PARTIALLY VERIFIED** |
| `GAT` (`GATConv` ×2, concat & avg heads) | `torch_geometric 2.8.1` (`torch 2.6.0+cpu`) | `module_hierarchy_fallback` | 884 / 884 | **PARTIALLY VERIFIED** |
| `GraphSAGE` (`SAGEConv` ×2) | `torch_geometric 2.8.1` (`torch 2.6.0+cpu`) | `module_hierarchy_fallback` | 1,576 / 1,576 | **PARTIALLY VERIFIED** |

> Note: `torch_geometric 2.8.1` fails to import on `torch 2.16.0+cpu` (`AttributeError: module 'torch.jit' has no attribute 'script'`), so PyG validation was executed in an isolated `torch 2.6.0+cpu` venv.
