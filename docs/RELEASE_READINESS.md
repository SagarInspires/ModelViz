# ModelViz 0.9.9 — Release Readiness Report

## Authoritative Version
- **Single source of truth:** `pyproject.toml` (`version = "0.9.8"`)
- **Runtime `modelviz.__version__`:** reads `importlib.metadata.version("modelviz")` with source-tree fallback `"0.9.8"`.
- **Verified Windows wheel:** `modelviz-0.9.8-py3-none-win_amd64.whl` (`389,397 B`, `Root-Is-Purelib: false`, `Tag: py3-none-win_amd64`, exclusive binary `modelviz/_bin/windows-x86_64/modelviz.exe` `716,288 B` verified as PE `x86_64`).

## Platform Verification Matrix
| Platform | Wheel Tag | Binary OS/Arch | Clean Install | Doctor | SVG Render | Final Status |
|---|---|---|---|---|---|---|
| Windows x86_64 | `py3-none-win_amd64` | PE `x86_64` | Yes | Yes | Yes (`2,308 B`) | **VERIFIED** |
| Linux x86_64 | `py3-none-manylinux_2_17_x86_64` | Pending CI | Pending CI | Pending CI | Pending CI | **UNVERIFIED** |
| macOS ARM64 | `py3-none-macosx_11_0_arm64` | Pending CI | Pending CI | Pending CI | Pending CI | **UNVERIFIED** |
| macOS x86_64 | — | — | — | — | — | **NOT TARGETED** |

## Latest Test Evidence (Unchanged Code Baseline)
- **Rust:** `cargo clippy --workspace --all-targets` (**0 warnings**), `cargo test --workspace` (**7 passed, 0 failed**, exit code **`0`**)
- **Python:** `python -m unittest discover -s python/tests -v` (**70 passed, 0 failed, 0 skipped**, exit code **`0`**)

## External Researcher Validation
- **Completed:** **No** (beta instructions and feedback template are ready in [BETA_TESTING.md](BETA_TESTING.md) and `.github/ISSUE_TEMPLATE/beta_feedback.md`).

## Top 3 Technical Risks Before `1.0.0`
1. **Unverified Linux & macOS wheel builds for `0.9.8`:** CI workflow is hardened and ready, but has not yet executed after the `0.9.6`–`0.9.9` changes.
2. **Untested real Hugging Face `transformers` and `torch_geometric` models:** Not installed locally; complex attention/GNN edge cases may surface in external testing.
3. **Dynamic control-flow extraction limits:** Models using inline tensor creation or dynamic branching inside `forward()` fall back to `module_hierarchy_fallback` (`unresolved` arcs).

## `1.0.0` Readiness Verdict
**Not yet.** Push to GitHub to run `release-wheels.yml` on Linux & macOS, then collect real external beta feedback before tagging `v1.0.0`.
