# Installing ModelViz

ModelViz ships a pure Rust visualization engine paired with a lightweight Python API. Prebuilt platform wheels bundle the compiled Rust executable so end users do **not** need a Rust toolchain.

## Standard Installation

```bash
pip install modelviz
```

With optional framework adapters:

```bash
pip install "modelviz[pytorch]"   # PyTorch FX, activations, attention & saliency
pip install "modelviz[sklearn]"   # scikit-learn estimators & pipelines
pip install "modelviz[onnx]"      # ONNX file / ModelProto inspection
pip install "modelviz[all]"       # All optional adapters
```

## Verify Installation

```bash
python -m modelviz --version
python -m modelviz doctor
python -m modelviz doctor --json
```

`modelviz doctor` checks Python, OS/architecture, Rust backend availability & source (`packaged`, `env:MODELVIZ_BIN`, `workspace`, or `path`), installed optional adapters, render formats, and working-directory write access. It never crashes when an optional framework is missing.

## Supported Platforms

| Platform | Architecture | Wheel CI Target |
|---|---|---|
| Windows | x86_64 | `x86_64-pc-windows-msvc` |
| Linux | x86_64 | `x86_64-unknown-linux-gnu` |
| macOS | ARM64 | `aarch64-apple-darwin` |
| macOS | x86_64 | `x86_64-apple-darwin` |

## Contributor / Editable Setup

```bash
cargo build --release -p modelviz-cli
python scripts/bundle_rust_binary.py target/release/modelviz.exe  # omit .exe on Linux/macOS
pip install -e ".[dev]"
```

## Troubleshooting

- **`Could not locate compiled Rust modelviz binary`:** Build with `cargo build --release -p modelviz-cli`, run `scripts/bundle_rust_binary.py`, or set `MODELVIZ_BIN=/path/to/modelviz(.exe)`.
- **GPU tensor passed to `visualize()`:** Move input tensors to CPU (`x.cpu()`); ModelViz is CPU-first by design.
- **No attention map captured:** Only `nn.MultiheadAttention` is currently instrumented; fused SDPA / FlashAttention kernels are reported honestly in `manifest.json`.
