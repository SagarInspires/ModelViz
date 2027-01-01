# Hugging Face Transformers Extraction Design (`torch.export` Study)

## Empirical Feasibility Results (`transformers 5.27.1`, `torch 2.16.0+cpu`, zero pretrained downloads)

| Model | `torch.fx.symbolic_trace` | `torch.export.export` | Nodes Captured |
|---|---|---|---:|
| `BertModel` | FAIL (`'Proxy' object does not support item assignment`) | **OK** | **123** |
| `BertForSequenceClassification` | FAIL (`co_varnames is too small`) | **OK** | **127** |
| `ViTModel` | FAIL (`'Proxy' object does not support item assignment`) | **OK** | **119** |
| `ViTForImageClassification` | FAIL (`Proxy object cannot be iterated`) | **OK** | **118** |
| `DistilBertModel` | FAIL (`'Proxy' object does not support item assignment`) | **OK** | **109** |

**5 / 5 real Hugging Face Transformers exported cleanly via `torch.export.export`.**

## Recommended Extraction Pipeline (for `0.9.17`)
1. **Primary:** `torch.fx.symbolic_trace` (fastest, no sample input required, preserves `nn.Module` hierarchy).
2. **Secondary (when sample `input_data` is supplied & FX fails):** `torch.export.export(model, (sample,))`:
   - Walks `ep.graph.nodes` (ATen ops + lifted parameter buffers mapped via `ep.graph_signature.inputs_to_parameters`).
   - Preserves real residual additions, layer norms, projections, embeddings, and scaled dot-product attention kernels.
   - Deduplicates parameters via existing `_param_storage_key`.
3. **Final fallback:** `module_hierarchy_fallback` (honest `unresolved` curved fan-out/fan-in arcs, zero fabricated edges).

## Important Caveat
`torch.export` returns a flattened ATen graph without original `nn.Module` nesting names — a follow-up grouping pass should use `nn_module_stack` metadata (when present on exported nodes) to reconstruct readable encoder/attention/FFN stages rather than inventing module boundaries.
