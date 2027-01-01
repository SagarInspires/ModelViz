# ModelViz 0.8.7 — Architecture Coverage & Graph Fidelity Audit

## CNN Overview Connectivity Audit Findings

The `v0.8.6` overview counts (`ResNet-50: 6/5`, `VGG-16: 4/3`, `MobileNetV2: 4/3`) are **legitimate top-level stage abstractions**, not dropped topology:

- **VGG-16 (`42/41` → `4/3`):** `Input → features (33 ops, 32 internal, 14.71M params) → classifier (7 ops, 6 internal, 123.64M params) → Output`.
- **MobileNetV2 (`155/164` → `4/3`):** `Input → features (151 ops, 160 internal, 15 skip, 2.22M params) → classifier (2 ops, 1 internal, 1.28M params) → Output`.
- **ResNet-50 (`177/192` → `6/5`):** `stem (5 ops) → layer1 (32 ops, 6 skip, proj) → layer2 (42 ops, 8 skip, proj) → layer3 (62 ops, 12 skip, proj) → layer4 (35 ops, 6 skip, proj) → Output`.

### Defect Caught & Fixed in `0.8.7`
- Previously, ungrouped `conv1` immediately following `Input` (`x`) inherited `x`'s stage key, merging `Input` into `stage_x`.
- **Fix:** `overview.py` excludes `input`/`output` boundary node IDs from predecessor stage inheritance, so `Input` and `Output` always remain distinct boundary pills.

## Extended Coverage Verified
- **sklearn ensembles:** `RandomForestClassifier`, `ExtraTreesClassifier`, `GradientBoostingClassifier`, `HistGradientBoostingClassifier`, `VotingClassifier`, `StackingClassifier`, and `Pipeline(ColumnTransformer, LogisticRegression)`.
- **U-Net:** even (`32×32`) and odd (`35×37`) spatial resolutions verified.
- **Still optional / not installed locally:** `transformers` (Hugging Face BERT / ViT) and `torch_geometric` (PyG GCN / GraphSAGE / GAT).
