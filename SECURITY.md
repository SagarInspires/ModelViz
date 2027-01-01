# Security Policy

ModelViz treats security as a release-blocking engineering requirement. No software can honestly claim to be bug-free or unhackable; our goal is to minimize attack surfaces, fail safely on untrusted input, and continuously verify mitigations.

## Supported Versions

| Version | Security Support |
|---|---|
| `0.6.x` / `0.7` | Active security fixes |
| `< 0.6` | Unsupported |

## Reporting a Vulnerability

Please report suspected vulnerabilities privately to the repository maintainers via GitHub Security Advisories (do **not** open a public issue with exploit details). Include:
- Affected version and OS/Python version
- Minimal reproduction steps or synthetic proof-of-concept file
- Expected vs actual behavior

## Security Boundaries & Honest Limitations

1. **Instantiated PyTorch models execute arbitrary Python code.** Calling `modelviz.visualize(model, input_data=x)` runs `model.forward()`. Never instantiate untrusted model architecture code outside an isolated container/VM.
2. **Pickle checkpoints are refused by path.** ModelViz rejects `.pt`, `.pth`, `.pkl`, and `.pickle` file paths directly. Instantiate trusted architecture code and load weights via `safetensors` or `torch.load(..., weights_only=True, map_location="cpu")`.
3. **ONNX inspection is static.** `onnx.load(..., load_external_data=False)` is enforced with file-size (`256 MiB`) and node-count (`50,000`) caps.
4. **Local-first, zero telemetry.** ModelViz performs no network calls, uploads, or background telemetry.
5. **Untrusted outputs.** Generated HTML reports include a strict offline Content Security Policy and avoid `innerHTML`, but should still be treated as untrusted when shared externally.
