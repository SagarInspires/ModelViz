"""Executable demo showing ModelViz Python -> Rust rendering end-to-end."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import modelviz
from modelviz import EdgeSpec, GroupSpec, ModelIR, NodeSpec, ParameterStats, Provenance, TensorSpec


def main() -> None:
    unet = ModelIR(
        name="PythonUNetDemo",
        family="unet",
        description="Generated from Python ModelIR through the Rust rendering engine",
        provenance=Provenance("python-api", "0.2.0", "verified_spec"),
        groups=[
            GroupSpec(id="enc", label="Encoder", role="encoder"),
            GroupSpec(id="bot", label="Bottleneck", role="bottleneck"),
            GroupSpec(id="dec", label="Decoder", role="decoder"),
        ],
        nodes=[
            NodeSpec("in", "Input CT", "Input", "input", outputs=[TensorSpec("x", (1, 1, 256, 256))]),
            NodeSpec("e1", "Enc Block 1", "Conv2d k=3x3 s=1 p=1", "conv2d", group="enc",
                     outputs=[TensorSpec("e1", (1, 64, 256, 256))],
                     params=ParameterStats(total=37_504, trainable=37_504)),
            NodeSpec("b1", "Bottleneck", "Conv2d k=3x3 s=1 p=1", "conv2d", group="bot",
                     outputs=[TensorSpec("b1", (1, 256, 64, 64))],
                     params=ParameterStats(total=590_080, trainable=590_080)),
            NodeSpec("d1", "Dec Block 1", "ConvT2d k=2x2 s=2", "conv_transpose2d", group="dec",
                     outputs=[TensorSpec("d1", (1, 64, 256, 256))],
                     params=ParameterStats(total=65_600, trainable=65_600)),
            NodeSpec("out", "Seg Mask", "Output", "output"),
        ],
        edges=[
            EdgeSpec("e1", "in", "e1"),
            EdgeSpec("e2", "e1", "b1"),
            EdgeSpec("e3", "b1", "d1"),
            EdgeSpec("e4", "e1", "d1", kind="skip_concat", label="skip 64ch"),
            EdgeSpec("e5", "d1", "out"),
        ],
        inputs=["in"],
        outputs=["out"],
    )

    out_dir = ROOT / "examples" / "python_research_report"
    rr = modelviz.research_report(unet)
    rr.save(out_dir)
    print(f"Saved coordinated research report to {out_dir}")


if __name__ == "__main__":
    main()
