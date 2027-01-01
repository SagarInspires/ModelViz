# ModelViz 0.9.7 — External Researcher Beta Testing Guide

Thank you for testing **ModelViz**! We want real-world model feedback before tagging `v1.0.0`.

## 1. Install
```bash
# Core engine (zero mandatory heavy ML deps)
pip install modelviz

# With PyTorch + torchvision
pip install "modelviz[vision]"

# With scikit-learn / ONNX / PNG export
pip install "modelviz[sklearn]"
pip install "modelviz[onnx]"
pip install "modelviz[png]"
```

Verify your environment:
```bash
python -m modelviz --version
python -m modelviz doctor
```

## 2. Minimal PyTorch Example
```python
import torch
import torchvision.models as models
import modelviz

model = models.resnet18(weights=None).eval()
x = torch.randn(1, 3, 224, 224)

report = modelviz.draw(model, input_data=x, style="atlas")
report.save("resnet18_atlas.svg")
```

## 3. Full Research Report Bundle
```python
report = modelviz.visualize(model, input_data=x, style="scientific")
report.save("resnet18_report")
```

## 4. What to Check (Beta Checklist)
- [ ] Installation succeeded without compiling Rust manually.
- [ ] `python -m modelviz doctor` reports `available: true` and `compatible: true`.
- [ ] Parameter counts match `sum(p.numel() for p in model.parameters())`.
- [ ] Residual/skip connections and parallel branches match your actual `forward()`.
- [ ] Generated SVG opens cleanly in a browser or vector editor (no clipped/overlapping text).
- [ ] No unexpected errors or missing operations — note exact fallback warnings if any.

## 5. Known Limitations (Honest Scope)
- Real Hugging Face `transformers` and `torch_geometric` models have not yet been tested end-to-end on our local dev machine.
- Models using dynamic Python control flow or inline tensor constructors (e.g., `torch.zeros(...)` inside `forward`) fall back to `module_hierarchy_fallback` and display curved `unresolved` fan-out/fan-in arcs instead of inventing sequential edges.
- Raw expanded CNN graphs (e.g., ResNet-50) are wide; use stage overview collapse (`modelviz.analysis.overview`) for single-column publication figures.
- Platform wheel verification status: **Windows x86_64** verified locally for `0.9.6`/`0.9.7`; **Linux x86_64** and **macOS ARM64** are configured in CI and pending release-tag verification.

## 6. How to Report a Bug
Include:
1. Output of `python -m modelviz doctor --json`.
2. Minimal reproducible model snippet (no pretrained checkpoints required).
3. Generated SVG (or error traceback) and what topology/label looked wrong.

## 7. Beta Validation Report Template
```markdown
- OS & Architecture:
- Python Version:
- Install Command:
- Framework & Version:
- Model Architecture & Input Shape:
- Expected Parameter Count vs ModelViz Count:
- SVG / HTML Generation: PASS / FAIL
- Visual Correctness (missing/fabricated edges, clipping):
- Category: Confirmed Bug | Unsupported Architecture | Inferred Detail | Runtime-Dependent | Config Issue
- `python -m modelviz doctor --json` output:
- Minimal Reproduction Snippet:
```
