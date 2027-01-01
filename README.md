# ModelViz (Rust)

A typesafe, zero-dependency Rust engine for turning ML/DL models into publication-grade architecture illustrations, interactive HTML explorers, comparative figures, and validated Universal Model IR (JSON).

## Design Principles

- **`#![forbid(unsafe_code)]`** across every crate in the workspace.
- **Zero external crate dependencies** (`std`-only) — instant builds, deterministic output, zero supply-chain risk.
- **Universal Model IR (`modelviz-core`)** — supports hierarchical subgraphs, cyclic/recurrent edges, tensor specs, parameter & FLOP stats, provenance metadata, coverage status (`verified`, `inferred`, `unresolved`, `unsupported`, `runtime_dependent`), and structural validation.
- **Architecture-aware layout (`modelviz-layout`)** — specialized layered and U-Net symmetric layouts with elevated residual skip arcs and bounding group containers.
- **Multi-style rendering (`modelviz-render`)** — `scientific` (Nature/IEEE), `technical` (blueprint grid), and `modern` (3D-inspired stacked feature-map blocks, dark slate), plus self-contained offline interactive HTML explorers and side-by-side comparison figures.

## Quick Start

```powershell
cargo test --workspace
cargo clippy --workspace --all-targets
cargo run -p modelviz-cli -- gallery --out-dir examples
```

### CLI Commands

```powershell
# List built-in reference models
cargo run -p modelviz-cli -- list

# Render a specific model in any style/format (svg, html, json)
cargo run -p modelviz-cli -- render resnet --style modern --format svg --out examples/resnet.svg
cargo run -p modelviz-cli -- render unet --style scientific --format html --out examples/unet.html

# Compare two models side by side
cargo run -p modelviz-cli -- compare resnet transformer --style modern --out examples/compare.svg

# Validate IR integrity and coverage
cargo run -p modelviz-cli -- validate transformer
```
