# ModelViz 0.8 — Reliability Report

## Summary

- **Rust Clippy (`--workspace --all-targets`):** 0 warnings, 0 errors (`#![forbid(unsafe_code)]`).
- **Rust unit tests:** 7 passed, 0 failed.
- **Python test suite:** **34 passed, 0 skipped, 0 failed** (23.8s).
- **Performance:** Eliminated quadratic `graph.node()` scans in `modelviz-layout` by indexing once into a `HashMap<&NodeId, &ModelNode>`, achieving near-linear scaling:
  - 100 nodes: **40.07 ms** median
  - 1,000 nodes: **116.23 ms** median
  - 5,000 nodes: **576.05 ms** median (4.96× for 5× nodes)
- **Reliability fixes added:**
  - Atomic file writes (`tempfile.mkstemp` + `os.replace`) in `ModelReport.save` and `ResearchReport.save`.
  - Byte-for-byte SVG & JSON determinism verified across repeated calls.
  - Zero forward-hook accumulation across 10 consecutive `visualize()` runs.
  - Thread-safe concurrent rendering verified with `ThreadPoolExecutor(max_workers=4)`.
  - All 0.7 / 0.7.1 security regression tests remain green.

## Known Remaining Work (for 0.9 / 1.0)
- Live execution of the CI wheel matrix on Linux `x86_64`, macOS `ARM64`, and macOS `x86_64` (only Windows `x86_64` executed locally in this environment).
- Pinning GitHub Actions to full commit SHAs and adding `pip-audit` / SBOM generation in CI.
- Fused SDPA / FlashAttention instrumentation beyond `nn.MultiheadAttention`.
