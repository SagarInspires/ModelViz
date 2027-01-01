# ModelViz Quickstart

A minimal guide to installing ModelViz, verifying the Rust backend, and generating your first architecture diagram.

## 1. Install
```bash
# Core engine (zero mandatory heavy ML deps)
pip install modelviz

# With PyTorch + torchvision
pip install "modelviz[vision]"
```

## 2. Verify Backend
```bash
python -m modelviz --version
python -m modelviz doctor
```
Confirm `rust_backend.available: true` and `compatible: true`.

## 3. Visualize a PyTorch Model & Export SVG
```python
import torch
import torchvision.models as models
import modelviz

model = models.resnet18(weights=None).eval()
x = torch.randn(1, 3, 224, 224)

report = modelviz.draw(model, input_data=x, style="atlas")
report.save("resnet18_atlas.svg")
```

## 4. Generate a Full Research Report
```python
report = modelviz.visualize(model, input_data=x, style="scientific")
report.save("resnet18_report")
```

## 5. Understand Unresolved Topology
If a model uses dynamic Python control flow or inline tensor creation inside `forward()`, ModelViz falls back to `module_hierarchy_fallback` and draws dashed `unresolved` arcs instead of inventing sequential connections.

## 6. Submit Beta Feedback
Use the **External Beta Feedback** issue template (`.github/ISSUE_TEMPLATE/beta_feedback.md`) and include `python -m modelviz doctor --json`.
