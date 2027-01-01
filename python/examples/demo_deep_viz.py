"""Generates real ModelViz 0.4 deep visualization reports for U-Net and Transformer."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import modelviz


class MedicalUNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enc1 = nn.Conv2d(1, 16, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.bot = nn.Conv2d(16, 32, 3, padding=1)
        self.up = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = nn.Conv2d(32, 16, 3, padding=1)
        self.head = nn.Conv2d(16, 2, 1)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.relu(self.enc1(x))
        b = self.relu(self.bot(self.pool(e1)))
        u = self.up(b)
        d1 = self.relu(self.dec1(torch.cat([u, e1], dim=1)))
        return self.head(d1)


class MiniViTEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(64)
        self.attn = nn.MultiheadAttention(64, num_heads=4, batch_first=True)
        self.ln2 = nn.LayerNorm(64)
        self.fc1 = nn.Linear(64, 128)
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(128, 64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h)
        x = x + attn_out
        return x + self.fc2(self.gelu(self.fc1(self.ln2(x))))


def main() -> None:
    torch.manual_seed(42)

    unet_out = ROOT / "examples" / "deep_report_unet"
    modelviz.visualize(
        MedicalUNet(),
        input_data=torch.randn(1, 1, 64, 64),
        style="modern",
    ).save(unet_out)
    print(f"Saved U-Net deep report to {unet_out}")

    vit_out = ROOT / "examples" / "deep_report_transformer"
    modelviz.visualize(
        MiniViTEncoder(),
        input_data=torch.randn(1, 16, 64),
        style="scientific",
    ).save(vit_out)
    print(f"Saved Transformer deep report to {vit_out}")


if __name__ == "__main__":
    main()
