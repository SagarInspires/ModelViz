"""scikit-learn adapter supporting Pipeline, ColumnTransformer, Trees, Ensembles,
SVC, KMeans, VotingClassifier, and StackingClassifier.

Requires optional dependency: ``pip install modelviz[sklearn]``.
"""

from __future__ import annotations

from typing import Any

from ..exceptions import ExtractionError
from ..ir import EdgeSpec, GroupSpec, ModelIR, NodeSpec, Provenance


def _describe_estimator(est: Any) -> tuple[str, str, dict[str, Any]]:
    cls = type(est).__name__
    if cls in {"DecisionTreeClassifier", "DecisionTreeRegressor"}:
        depth = est.get_depth() if hasattr(est, "tree_") else (est.max_depth or 0)
        leaves = est.get_n_leaves() if hasattr(est, "tree_") else 0
        return (
            f"Tree (d={depth}, L={leaves})",
            "decision_tree",
            {"max_depth": int(depth or 0), "leaves": int(leaves or 0)},
        )
    if cls in {"StandardScaler", "MinMaxScaler", "RobustScaler", "OneHotEncoder", "PCA"}:
        return cls, "transform", {}
    if cls in {"VotingClassifier", "StackingClassifier"}:
        return f"Aggregate ({cls})", "ensemble_aggregator", {}
    if cls in {"RandomForestClassifier", "RandomForestRegressor"}:
        n = getattr(est, "n_estimators", 0)
        return f"RandomForest ({n} trees)", "ensemble_aggregator", {}
    return cls, "transform", {}


def extract_sklearn_model(model: Any) -> ModelIR:
    """Introspects a scikit-learn estimator or pipeline into :class:`ModelIR`."""
    try:
        import sklearn
    except ImportError as exc:
        raise ExtractionError(
            "scikit-learn is not installed. Install it with: pip install modelviz[sklearn]"
        ) from exc

    ir = ModelIR(
        name=type(model).__name__,
        family="classical_ensemble",
        description="Extracted from scikit-learn estimator hierarchy",
        provenance=Provenance(
            framework="sklearn",
            framework_version=getattr(sklearn, "__version__", "unknown"),
            extraction_mode="introspection",
        ),
    )

    edge_counter = 0

    def add_edge(src: str, dst: str, kind: str = "data_flow", label: str | None = None) -> None:
        nonlocal edge_counter
        edge_counter += 1
        ir.edges.append(EdgeSpec(id=f"e{edge_counter}", source=src, target=dst, kind=kind, label=label))

    def visit(est: Any, prefix: str, prev_ids: list[str], group: str | None = None) -> list[str]:
        cls = type(est).__name__

        if cls == "Pipeline" and hasattr(est, "steps"):
            cur = prev_ids
            for step_name, step_est in est.steps:
                cur = visit(step_est, f"{prefix}_{step_name}", cur, group=group)
            return cur

        if cls == "ColumnTransformer" and hasattr(est, "transformers"):
            gid = f"{prefix}_cols"
            ir.groups.append(GroupSpec(id=gid, label=f"ColumnTransformer ({prefix})", role="block"))
            out_ids: list[str] = []
            for t_name, t_est, cols in est.transformers:
                if t_est == "drop":
                    continue
                if t_est == "passthrough":
                    nid = f"{prefix}_{t_name}"
                    ir.nodes.append(
                        NodeSpec(id=nid, name=t_name, op="passthrough", op_type="transform", group=gid)
                    )
                    for pid in prev_ids:
                        add_edge(pid, nid, label=str(cols)[:20])
                    out_ids.append(nid)
                else:
                    out_ids.extend(visit(t_est, f"{prefix}_{t_name}", prev_ids, group=gid))
            concat_id = f"{prefix}_concat"
            ir.nodes.append(
                NodeSpec(id=concat_id, name="Concat", op="Concat", op_type="concat")
            )
            for oid in out_ids:
                add_edge(oid, concat_id)
            return [concat_id]

        if cls in {"RandomForestClassifier", "RandomForestRegressor"}:
            gid = f"{prefix}_forest"
            ir.groups.append(GroupSpec(id=gid, label=f"{cls} Ensemble", role="ensemble"))
            trees = list(getattr(est, "estimators_", []))
            sample = trees[:4]
            tree_ids: list[str] = []
            if sample:
                for idx, tree in enumerate(sample, start=1):
                    op_sig, op_type, extra = _describe_estimator(tree)
                    tid = f"{prefix}_tree_{idx}"
                    ir.nodes.append(
                        NodeSpec(
                            id=tid,
                            name=f"Tree #{idx}",
                            op=op_sig,
                            op_type=op_type,
                            group=gid,
                            extra=extra,
                        )
                    )
                    for pid in prev_ids:
                        add_edge(pid, tid)
                    tree_ids.append(tid)
            else:
                tid = f"{prefix}_unfitted"
                n = getattr(est, "n_estimators", 100)
                ir.nodes.append(
                    NodeSpec(
                        id=tid,
                        name=cls,
                        op=f"{n} Trees (unfitted)",
                        op_type="decision_tree",
                        group=gid,
                        coverage="inferred",
                    )
                )
                for pid in prev_ids:
                    add_edge(pid, tid)
                tree_ids.append(tid)

            agg_id = f"{prefix}_agg"
            ir.nodes.append(
                NodeSpec(
                    id=agg_id,
                    name="Ensemble Vote",
                    op="Aggregate (mean/vote)",
                    op_type="ensemble_aggregator",
                )
            )
            for tid in tree_ids:
                add_edge(tid, agg_id, kind="ensemble_vote")
            return [agg_id]

        if cls in {"VotingClassifier", "StackingClassifier"} and hasattr(est, "estimators"):
            gid = f"{prefix}_ens"
            ir.groups.append(GroupSpec(id=gid, label=cls, role="ensemble"))
            branch_ids: list[str] = []
            for e_name, e_est in est.estimators:
                branch_ids.extend(visit(e_est, f"{prefix}_{e_name}", prev_ids, group=gid))
            agg_id = f"{prefix}_agg"
            op_sig, op_type, extra = _describe_estimator(est)
            ir.nodes.append(
                NodeSpec(id=agg_id, name=cls, op=op_sig, op_type=op_type, extra=extra)
            )
            for bid in branch_ids:
                add_edge(bid, agg_id, kind="ensemble_vote")
            return [agg_id]

        op_sig, op_type, extra = _describe_estimator(est)
        nid = prefix
        ir.nodes.append(
            NodeSpec(id=nid, name=cls, op=op_sig, op_type=op_type, group=group, extra=extra)
        )
        for pid in prev_ids:
            add_edge(pid, nid)
        return [nid]

    ir.nodes.append(NodeSpec(id="input", name="Input Features", op="Input", op_type="input"))
    ir.inputs.append("input")
    tail_ids = visit(model, "est", ["input"])
    ir.nodes.append(NodeSpec(id="output", name="Prediction", op="Output", op_type="output"))
    ir.outputs.append("output")
    for tid in tail_ids:
        add_edge(tid, "output")

    return ir
