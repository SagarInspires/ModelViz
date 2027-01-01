# ModelViz 0.8.2 — Distribution Fix Report

## Confirmed Production Bug

Installing directly from GitHub in Google Colab:

```bash
pip install git+https://github.com/SagarInspires/ModelViz.git
```

built a pure-Python wheel (`modelviz-0.8.1-py3-none-any.whl`) with **no** `_bin/` directory (`Binary directory exists: False`) because:
1. `.gitignore` excluded `python/modelviz/_bin/` from git.
2. `pyproject.toml` had no `MANIFEST.in` / `include-package-data = true` and no Rust build hook.
3. GitHub Actions previously uploaded wheels as ephemeral workflow artifacts rather than publishing them to **GitHub Releases**.

## Selected Distribution Architecture (Approach 1 — Platform Wheels via GitHub Releases)

1. `MANIFEST.in` + `include-package-data = true` in `pyproject.toml` guarantee `python/modelviz/_bin/<os>-<arch>/<exe>` is included in every wheel and sdist.
2. `.github/workflows/release-wheels.yml` builds all 4 platform Rust release binaries (`windows-x86_64`, `linux-x86_64`, `macos-arm64`, `macos-x86_64`), **asserts with `zipfile` that the exact binary is inside each wheel**, tests clean-venv installation + `modelviz doctor --json`, runs `tests/integration/test_linux_distribution.py` (real `torchvision.models.resnet18`) on `linux-x86_64`, and **publishes the verified wheels directly to GitHub Releases** on every `v*` tag!

## Google Colab Installation Command (Zero Rust Needed)

Once the `v0.8.2` GitHub Actions workflow completes and publishes the release wheel:

```python
!pip install --no-cache-dir \
  https://github.com/SagarInspires/ModelViz/releases/download/v0.8.2/modelviz-0.8.2-py3-none-manylinux_2_17_x86_64.whl
```

Then run:

```python
import torch, torchvision.models as models, modelviz

model = models.resnet18(weights=None).eval()
x = torch.randn(1, 3, 224, 224)
report = modelviz.visualize(model, input_data=x, style="scientific")
report.save("/content/resnet18_output")
```

## Verification Status

| Platform | Status |
|---|---|
| Windows `x86_64` | **Verified locally** (all 39 Python tests + 7 Rust tests pass) |
| Linux `x86_64` (Colab) | **Triggered via `v0.8.2` tag** — verify run status under GitHub Actions tab |
| macOS `ARM64` / `x86_64` | **Triggered via `v0.8.2` tag** — verify run status under GitHub Actions tab |
