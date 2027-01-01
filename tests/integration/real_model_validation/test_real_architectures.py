"""Real-world architecture validation suite for ModelViz 0.8.5."""

from __future__ import annotations

import importlib.util
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python"))

import modelviz
from modelviz.adapters.pytorch import extract_pytorch_model
from modelviz.analysis import collapse_to_stage_overview

HAS_TORCHVISION = importlib.util.find_spec("torchvision") is not None
HAS_PYG = importlib.util.find_spec("torch_geometric") is not None


class _ResNetBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.downsample = (
            nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False),
                nn.BatchNorm2d(c_out),
            )
            if stride != 1 or c_in != c_out
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class _MiniResNet50Style(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU())
        self.layer1 = nn.Sequential(_ResNetBlock(16, 16), _ResNetBlock(16, 16))
        self.layer2 = nn.Sequential(_ResNetBlock(16, 32, stride=2), _ResNetBlock(32, 32))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(32, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = torch.flatten(self.pool(x), 1)
        return self.fc(x)


class _MiniVGG(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(32 * 8 * 8, 10))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class _MiniDecoderTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(64, 32)
        self.ln1 = nn.LayerNorm(32)
        self.attn = nn.MultiheadAttention(32, num_heads=4, batch_first=True)
        self.ln2 = nn.LayerNorm(32)
        self.fc1 = nn.Linear(32, 64)
        self.fc2 = nn.Linear(64, 32)
        self.head = nn.Linear(32, 64)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb(idx)
        h = self.ln1(x)
        a, _ = self.attn(h, h, h)
        x = x + a
        x = x + self.fc2(torch.relu(self.fc1(self.ln2(x))))
        return self.head(x)


class _MiniUNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enc1 = nn.Conv2d(1, 16, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.bot = nn.Conv2d(16, 32, 3, padding=1)
        self.up = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = nn.Conv2d(32, 16, 3, padding=1)
        self.out = nn.Conv2d(16, 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = torch.relu(self.enc1(x))
        b = torch.relu(self.bot(self.pool(e1)))
        u = self.up(b)
        return self.out(torch.relu(self.dec1(torch.cat([u, e1], dim=1))))


class TestRealModelValidation(unittest.TestCase):
    def _assert_valid_pytorch(self, model: nn.Module, x: torch.Tensor) -> None:
        expected_params = sum(int(p.numel()) for p in model.parameters())
        expected_trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)

        ir = extract_pytorch_model(model, input_shape=tuple(x.shape))
        got_params = sum(n.params.total for n in ir.nodes if not n.params.shared)
        got_trainable = sum(n.params.trainable for n in ir.nodes if not n.params.shared)
        self.assertEqual(got_params, expected_params)
        self.assertEqual(got_trainable, expected_trainable)

        rep = modelviz.draw(ir, style="scientific")
        self.assertTrue(rep.validation is not None and rep.validation["is_valid"])
        # Parse SVG XML to guarantee well-formed vector output
        ET.fromstring(rep.svg)

        ov = collapse_to_stage_overview(ir)
        self.assertGreaterEqual(len(ov.nodes), 2)

    def test_resnet_style_with_projection_shortcuts(self) -> None:
        self._assert_valid_pytorch(_MiniResNet50Style(), torch.randn(1, 3, 32, 32))

    def test_vgg_style_cnn(self) -> None:
        self._assert_valid_pytorch(_MiniVGG(), torch.randn(1, 3, 32, 32))

    def test_unet_skip_concat(self) -> None:
        self._assert_valid_pytorch(_MiniUNet(), torch.randn(1, 1, 32, 32))

    def test_decoder_only_transformer(self) -> None:
        m = _MiniDecoderTransformer()
        idx = torch.randint(0, 64, (1, 12))
        expected = sum(int(p.numel()) for p in m.parameters())
        ir = extract_pytorch_model(m)
        got = sum(n.params.total for n in ir.nodes if not n.params.shared)
        self.assertEqual(got, expected)
        rep = modelviz.draw(ir, style="scientific")
        ET.fromstring(rep.svg)

    @unittest.skipUnless(HAS_TORCHVISION, "torchvision not installed in local environment")
    def test_torchvision_resnet18(self) -> None:
        import torchvision.models as models

        self._assert_valid_pytorch(models.resnet18(weights=None).eval(), torch.randn(1, 3, 224, 224))

    @unittest.skipUnless(HAS_PYG, "torch_geometric not installed in local environment")
    def test_pyg_gcn_placeholder(self) -> None:
        self.assertTrue(HAS_PYG)


if __name__ == "__main__":
    unittest.main()
