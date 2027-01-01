# ModelViz Threat Model (STRIDE)

## Trust Boundaries

1. **User/External Input → Python Adapters:** `.onnx` files, `.pt`/`.pth` paths (rejected), user-supplied tensor shapes, model names/metadata. **Untrusted.**
2. **Python Adapter → Rust CLI Bridge:** Canonical JSON IR passed over stdin (`argument-array` subprocess, zero `shell=True`, 32 MiB cap, 30s timeout). **Conditionally trusted / validated in Rust.**
3. **Rust IR → SVG / Interactive HTML Output:** Rendered documents opened in browsers or embedded in papers. **Untrusted strings escaped; strict offline CSP.**

## STRIDE Assessment

| Threat | Component | Mitigation | Residual Risk |
|---|---|---|---|
| **Spoofing** | Backend binary lookup | Prefer packaged `modelviz/_bin/` binary; explicit `MODELVIZ_BIN` override | Compromised host `PATH` if no packaged binary present |
| **Tampering** | Malicious JSON IR / SVG labels | XML/HTML escaping, `\u003c` JSON-in-script escaping, DOM `textContent` (zero `innerHTML`) | Browser SVG parser quirks outside ModelViz |
| **Repudiation** | Report provenance | `manifest.json` records framework, version, extraction mode, skipped figures, validation | No cryptographic signing yet |
| **Information Disclosure** | Telemetry / local files | Local-first, zero network calls, no external CDN scripts, no `load_external_data` in ONNX | User-shared SVG/HTML contains model architecture |
| **Denial of Service** | Crafted JSON / huge ONNX | `MAX_JSON_BYTES=32MiB`, `MAX_JSON_DEPTH=64`, `MAX_GRAPH_NODES=50k`, `MAX_GRAPH_EDGES=200k`, `MAX_ONNX_FILE_BYTES=256MiB`, 30s subprocess timeout | `weights_only=True` pickle DoS if user loads externally |
| **Elevation of Privilege** | Pickle checkpoints | Reject `.pt`/`.pth`/`.pkl`/`.pickle` paths directly; recommend `safetensors` | Arbitrary code inside user-instantiated `nn.Module.forward()` |
