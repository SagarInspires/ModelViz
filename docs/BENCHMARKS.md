# ModelViz Benchmarks

See [PERFORMANCE_REPORT_08.md](PERFORMANCE_REPORT_08.md) and raw JSON results in `benchmarks/perf_08.json`.

| Benchmark | Runs | Median (ms) | p95 (ms) | Peak Python Alloc (KB) | SVG Bytes |
|---|---:|---:|---:|---:|---:|
| Synthetic DAG (100 nodes) | 5 | 40.07 | 214.97 | 659.6 | 80,574 |
| Synthetic DAG (1,000 nodes) | 3 | 116.23 | 120.09 | 6,281.2 | 771,848 |
| Synthetic DAG (5,000 nodes) | 3 | 576.05 | 590.36 | 31,465.6 | 3,869,380 |
| PyTorch CNN full `visualize()` | 3 | 776.03 | 2,062.03 | 41,473.4 | 14,570 |

Run locally:

```bash
python python/benchmarks/bench_v08.py
python python/benchmarks/validate_models.py
```
