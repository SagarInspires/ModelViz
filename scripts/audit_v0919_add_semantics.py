"""ModelViz 0.9.19 — Audit of all aten.add.Tensor semantic roles across 5 HF models."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import torch
from transformers import (
    BertConfig,
    BertForSequenceClassification,
    BertModel,
    DistilBertConfig,
    DistilBertModel,
    ViTConfig,
    ViTForImageClassification,
    ViTModel,
)

from modelviz.adapters.pytorch import extract_pytorch_model


def main() -> int:
    bc = BertConfig(vocab_size=512, hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128, max_position_embeddings=64, num_labels=2)
    vc = ViTConfig(image_size=64, patch_size=16, num_channels=3, hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128, num_labels=4)
    dc = DistilBertConfig(vocab_size=512, dim=64, n_layers=2, n_heads=4, hidden_dim=128, max_position_embeddings=64)
    ids = torch.randint(0, 512, (1, 12))
    img = torch.randn(1, 3, 64, 64)

    specs = [
        ("bert", BertModel(bc).eval(), (ids,)),
        ("bert_sequence_classification", BertForSequenceClassification(bc).eval(), (ids,)),
        ("vit", ViTModel(vc).eval(), (img,)),
        ("vit_image_classification", ViTForImageClassification(vc).eval(), (img,)),
        ("distilbert", DistilBertModel(dc).eval(), (ids,)),
    ]

    global_roles: Counter[str] = Counter()
    all_adds: list[dict] = []
    by_model: dict[str, dict[str, int]] = {}

    for name, model, args in specs:
        ir = extract_pytorch_model(model, sample_input=args)
        model_roles: Counter[str] = Counter()
        for n in ir.nodes:
            if n.op_type != "add":
                continue
            role = str(n.extra.get("add_role", "unclassified"))
            model_roles[role] += 1
            global_roles[role] += 1
            inc = [e for e in ir.edges if e.target == n.id]
            all_adds.append({
                "model": name,
                "node_id": n.id,
                "node_name": n.name,
                "add_role": role,
                "incoming_edges": [{"source": e.source, "kind": e.kind, "label": e.label} for e in inc],
            })
        by_model[name] = dict(model_roles)
        print(f"  {name:<28s}: {dict(model_roles)}", flush=True)

    out = ROOT / "figure_analysis" / "add_semantics_audit_0919.json"
    out.write_text(
        json.dumps(
            {
                "total_add_nodes": len(all_adds),
                "by_role_total": dict(global_roles),
                "by_model": by_model,
                "records": all_adds,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Total adds: {len(all_adds)} | roles: {dict(global_roles)}")
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
