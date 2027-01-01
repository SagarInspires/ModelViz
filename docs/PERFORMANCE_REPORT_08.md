# ModelViz 0.8 — Performance & Scalability Report

- **Platform:** Windows-11-10.0.26300-SP0 (AMD64)
- **Python:** 3.13.17 · **PyTorch:** 2.16.0+cpu

| Benchmark | Runs | Median (ms) | p95 (ms) | Peak Python Alloc (KB) | SVG Bytes |
|---|---:|---:|---:|---:|---:|
| Synthetic DAG (100 nodes) | 5 | 40.07 | 214.97 | 659.6 | 80,574 |
| Synthetic DAG (1,000 nodes) | 3 | 116.23 | 120.09 | 6281.2 | 771,848 |
| Synthetic DAG (5,000 nodes) | 3 | 576.05 | 590.36 | 31465.6 | 3,869,380 |
| PyTorch CNN full visualize() | 3 | 776.03 | 2062.03 | 41473.4 | 14,570 |
