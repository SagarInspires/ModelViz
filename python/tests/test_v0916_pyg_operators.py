"""ModelViz 0.9.16 — PyG operator recognition unit tests (zero PyG install required)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modelviz.adapters.pytorch import _map_module_op


class TestV0916PyGOperators(unittest.TestCase):
    def test_pyg_not_imported_by_modelviz(self) -> None:
        import modelviz  # noqa: F401

        self.assertNotIn("torch_geometric", sys.modules)

    def test_recognizes_gcn_gat_sage_by_module_origin(self) -> None:
        GCNConv = type(
            "GCNConv",
            (),
            {
                "__module__": "torch_geometric.nn.conv.gcn_conv",
                "in_channels": 16,
                "out_channels": 32,
                "normalize": True,
                "add_self_loops": True,
                "cached": False,
                "bias": object(),
            },
        )
        op, op_type, extra = _map_module_op(GCNConv())
        self.assertEqual(op_type, "message_passing")
        self.assertIn("GCNConv 16->32", op)
        self.assertEqual(extra["aggregation"], "norm_sum")

        GATConv = type(
            "GATConv",
            (),
            {
                "__module__": "torch_geometric.nn.conv.gat_conv",
                "in_channels": 16,
                "out_channels": 8,
                "heads": 4,
                "concat": False,
                "dropout": 0.1,
                "add_self_loops": True,
                "edge_dim": None,
            },
        )
        op, op_type, extra = _map_module_op(GATConv())
        self.assertEqual(op_type, "message_passing")
        self.assertIn("h=4, avg", op)
        self.assertFalse(extra["concat"])

        SAGEConv = type(
            "SAGEConv",
            (),
            {
                "__module__": "torch_geometric.nn.conv.sage_conv",
                "in_channels": 16,
                "out_channels": 32,
                "aggr": "max",
                "normalize": False,
                "root_weight": True,
                "project": False,
            },
        )
        op, op_type, extra = _map_module_op(SAGEConv())
        self.assertEqual(op_type, "message_passing")
        self.assertIn("aggr=max", op)

    def test_non_pyg_class_named_gcnconv_not_misclassified(self) -> None:
        FakeGCN = type("GCNConv", (), {"__module__": "user_custom.layers"})
        _op, op_type, _extra = _map_module_op(FakeGCN())
        self.assertEqual(op_type, "custom")


if __name__ == "__main__":
    unittest.main()
