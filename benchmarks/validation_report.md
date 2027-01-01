# ModelViz 0.3 — Real-World Model Validation Report

| Model | Framework | Status | Mode | Nodes | Edges | Params (got/exp) | Verified % | Inferred % | RuntimeDep % | Rust Valid | Extract ms | Render ms | SVG Bytes | Notes |
|---|---|---|---|---:|---:|---|---:|---:|---:|---|---:|---:|---:|---|
| MiniResNet | pytorch 2.16.0+cpu | **PASS** | `static_fx` | 22 | 23 | 38,410/38,410 | 100.0% | 0.0% | 0.0% | yes | 1243.0 | 40.6 | 26,990 |  |
| MiniMobileNetBlock | pytorch 2.16.0+cpu | **PASS** | `static_fx` | 8 | 8 | 1,968/1,968 | 100.0% | 0.0% | 0.0% | yes | 6.6 | 27.3 | 13,168 |  |
| MiniTransformerEncoder | pytorch 2.16.0+cpu | **PASS** | `static_fx` | 12 | 13 | 49,984/49,984 | 100.0% | 0.0% | 0.0% | yes | 7.3 | 33.1 | 16,873 |  |
| MiniUNet | pytorch 2.16.0+cpu | **PASS** | `static_fx` | 12 | 12 | 11,522/11,522 | 100.0% | 0.0% | 0.0% | yes | 18.5 | 32.7 | 17,001 |  |
| LSTMModel | pytorch 2.16.0+cpu | **PARTIAL** | `module_hierarchy_fallback` | 3 | 2 | 14,848/14,848 | 66.7% | 0.0% | 33.3% | yes | 3.3 | 26.5 | 7,400 | fallback mode (module_hierarchy_fallback) |
| GRUModel | pytorch 2.16.0+cpu | **PARTIAL** | `module_hierarchy_fallback` | 3 | 2 | 4,800/4,800 | 66.7% | 0.0% | 33.3% | yes | 2.0 | 25.2 | 7,393 | fallback mode (module_hierarchy_fallback) |
| SharedWeightMLP | pytorch 2.16.0+cpu | **PASS** | `static_fx` | 7 | 6 | 1,188/1,188 | 100.0% | 0.0% | 0.0% | yes | 3.3 | 27.0 | 11,365 |  |
| DynamicBranchNet | pytorch 2.16.0+cpu | **PARTIAL** | `module_hierarchy_fallback` | 5 | 4 | 408/408 | 40.0% | 0.0% | 60.0% | yes | 2.2 | 33.7 | 9,250 | fallback mode (module_hierarchy_fallback) |
| Scaler+LogReg Pipeline | sklearn 1.10.0 | **PASS** | `introspection` | 4 | 3 | 0/— | 100.0% | 0.0% | 0.0% | yes | 3.2 | 29.4 | 8,088 |  |
| ColumnTransformer | sklearn 1.10.0 | **PASS** | `introspection` | 5 | 5 | 0/— | 100.0% | 0.0% | 0.0% | yes | 0.1 | 27.7 | 9,390 |  |
| RandomForestClassifier | sklearn 1.10.0 | **PASS** | `introspection` | 7 | 9 | 0/— | 100.0% | 0.0% | 0.0% | yes | 0.5 | 29.6 | 12,452 |  |
| GradientBoostingClassifier | sklearn 1.10.0 | **PASS** | `introspection` | 3 | 2 | 0/— | 100.0% | 0.0% | 0.0% | yes | 0.1 | 25.2 | 7,363 |  |
| VotingClassifier | sklearn 1.10.0 | **PASS** | `introspection` | 5 | 5 | 0/— | 100.0% | 0.0% | 0.0% | yes | 0.1 | 31.7 | 9,429 |  |
| StackingClassifier | sklearn 1.10.0 | **PASS** | `introspection` | 6 | 6 | 0/— | 83.3% | 16.7% | 0.0% | yes | 0.1 | 28.2 | 10,928 |  |
| OnnxGemmRelu (dynamic batch) | onnx 1.24.0 | **PASS** | `onnx_proto` | 4 | 3 | 136/136 | 100.0% | 0.0% | 0.0% | yes | 3.2 | 33.3 | 8,541 |  |
| OnnxMultiInput | onnx 1.24.0 | **PASS** | `onnx_proto` | 5 | 4 | 0/0 | 100.0% | 0.0% | 0.0% | yes | 4.1 | 32.1 | 8,911 |  |

**Summary:** 13 PASS · 3 PARTIAL · 0 FAIL (Total: 16)
