"""ModelViz 0.9.18 — Exact Source ExportedProgram -> ModelViz IR Integrity Audit."""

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

    report_models: list[dict] = []
    global_ops: Counter[str] = Counter()

    for name, model, args in specs:
        was_training = model.training
        ep = torch.export.export(model, args)
        sig = ep.graph_signature
        lifted_params = set(sig.inputs_to_parameters.keys())
        lifted_buffers = set(sig.inputs_to_buffers.keys())
        lifted = lifted_params | lifted_buffers

        src_nodes = list(ep.graph.nodes)
        src_placeholders = [n for n in src_nodes if n.op == "placeholder"]
        src_model_inputs = [n for n in src_placeholders if n.name not in lifted]
        src_call_fn = [n for n in src_nodes if n.op == "call_function"]
        src_outputs = [n for n in src_nodes if n.op == "output"]

        src_non_lifted_deps = 0
        for n in src_nodes:
            if n.op == "placeholder" and n.name in lifted:
                continue
            seen: set[str] = set()
            for a in n.all_input_nodes:
                if a.name not in lifted and a.name not in seen:
                    seen.add(a.name)
                    src_non_lifted_deps += 1

        ir = extract_pytorch_model(model, sample_input=args)
        still_training = model.training

        for n in src_call_fn:
            global_ops[str(n.target)] += 1

        ir_verified = sum(1 for n in ir.nodes if n.coverage == "verified")
        ir_inferred = sum(1 for n in ir.nodes if n.coverage == "inferred")
        ir_skips = sum(1 for e in ir.edges if e.kind == "residual_skip")
        ir_data = sum(1 for e in ir.edges if e.kind == "data_flow")

        expected_ir_nodes = len(src_nodes) - len(lifted)
        rec = {
            "model": name,
            "source_total_nodes": len(src_nodes),
            "source_lifted_params": len(lifted_params),
            "source_lifted_buffers": len(lifted_buffers),
            "source_model_inputs": len(src_model_inputs),
            "source_call_function": len(src_call_fn),
            "source_outputs": len(src_outputs),
            "expected_ir_nodes": expected_ir_nodes,
            "actual_ir_nodes": len(ir.nodes),
            "node_accounting_exact": len(ir.nodes) == expected_ir_nodes,
            "source_non_lifted_edges": src_non_lifted_deps,
            "actual_ir_edges": len(ir.edges),
            "edge_accounting_exact": len(ir.edges) == src_non_lifted_deps,
            "ir_verified_ops": ir_verified,
            "ir_generic_inferred_ops": ir_inferred,
            "ir_residual_skip_edges": ir_skips,
            "ir_data_flow_edges": ir_data,
            "training_mode_preserved": was_training == still_training,
        }
        report_models.append(rec)
        print(
            f"  {name:<28s} | src={len(src_nodes):3d} - lifted={len(lifted):2d} = {expected_ir_nodes:2d} | "
            f"IR={len(ir.nodes):2d} ({'EXACT' if rec['node_accounting_exact'] else 'DIFF'}) | "
            f"edges={len(ir.edges):3d}/{src_non_lifted_deps:3d} ({'EXACT' if rec['edge_accounting_exact'] else 'DIFF'}) | "
            f"verified={ir_verified:2d} inferred={ir_inferred:2d} skips={ir_skips:2d}",
            flush=True,
        )

    out = ROOT / "figure_analysis" / "export_integrity_audit_0918.json"
    out.write_text(
        json.dumps(
            {
                "models": report_models,
                "aten_op_frequency_across_5_models": dict(global_ops.most_common()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
