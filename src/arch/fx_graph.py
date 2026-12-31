"""torch.fx Computation DAG parser for MetaNN child architectures.

Converts any PyTorch ``nn.Module`` built from the MetaNN primitive vocabulary into a
standardized Computation DAG containing:
- ``node_features``: FloatTensor [N, 6] with columns:
    [op_type_id, in_dim, out_dim, activation_id, is_residual, depth_pos]
- ``edge_index_fwd``: LongTensor [2, E] (source -> dest)
- ``edge_index_rev``: LongTensor [2, E] (dest -> source)
- Exact mapping between DAG node indices, ``fx.Node`` targets, and
  ``module.named_parameters()`` keys for Phase 2 decoding and forward updates.
"""

from __future__ import annotations

import itertools
import operator
from dataclasses import dataclass, field
from typing import Any

_DAG_ID_COUNTER = itertools.count(1)

import torch
import torch.fx as fx
import torch.nn as nn

from src.arch.primitives import (
    GELU,
    LayerNorm,
    Linear,
    PRIMITIVE_LEAF_TYPES,
    RMSNorm,
    ResidualAdd,
    SiLU,
)

OP_TYPE_TO_ID: dict[str, int] = {
    "placeholder": 0,
    "linear": 1,
    "layernorm": 2,
    "rmsnorm": 3,
    "gelu": 4,
    "silu": 5,
    "residual_add": 6,
    "mul": 7,
    "reshape": 8,
    "other": 9,
    "output": 10,
}

ID_TO_OP_TYPE: dict[int, str] = {v: k for k, v in OP_TYPE_TO_ID.items()}

ACTIVATION_TO_ID: dict[str, int] = {
    "none": 0,
    "gelu": 1,
    "silu": 2,
}


class PrimitiveTracer(fx.Tracer):
    """FX tracer that keeps MetaNN leaf primitives atomic (including RMSNorm/ResidualAdd)."""

    def is_leaf_module(self, m: nn.Module, module_qualified_name: str) -> bool:
        if isinstance(m, PRIMITIVE_LEAF_TYPES):
            return True
        return super().is_leaf_module(m, module_qualified_name)


@dataclass
class DAGGraph:
    """Standardized Computation DAG extracted from a PyTorch ``nn.Module``."""

    node_features: torch.Tensor  # [N, 6] float32
    edge_index_fwd: torch.Tensor  # [2, E] int64
    edge_index_rev: torch.Tensor  # [2, E] int64
    node_names: list[str]
    node_ops: list[str]
    node_targets: list[str]
    node_param_names: dict[int, list[str]] = field(default_factory=dict)
    param_to_node: dict[str, int] = field(default_factory=dict)
    node_shapes: dict[int, tuple[int, int]] = field(default_factory=dict)
    feature_names: tuple[str, ...] = (
        "op_type_id",
        "in_dim",
        "out_dim",
        "activation_id",
        "is_residual",
        "depth_pos",
    )
    dag_id: int = field(default_factory=lambda: next(_DAG_ID_COUNTER))

    @property
    def num_nodes(self) -> int:
        return int(self.node_features.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edge_index_fwd.shape[1])

    def to(self, device: torch.device | str) -> "DAGGraph":
        """Move graph tensors to the target device."""
        return DAGGraph(
            node_features=self.node_features.to(device),
            edge_index_fwd=self.edge_index_fwd.to(device),
            edge_index_rev=self.edge_index_rev.to(device),
            node_names=self.node_names,
            node_ops=self.node_ops,
            node_targets=self.node_targets,
            node_param_names=self.node_param_names,
            param_to_node=self.param_to_node,
            node_shapes=self.node_shapes,
            feature_names=self.feature_names,
            dag_id=self.dag_id,
        )


def _extract_input_nodes(args: tuple[Any, ...], kwargs: dict[str, Any]) -> list[fx.Node]:
    """Recursively collect all fx.Node dependencies from a node's args/kwargs."""
    found: list[fx.Node] = []

    def _visit(obj: Any) -> None:
        if isinstance(obj, fx.Node):
            found.append(obj)
        elif isinstance(obj, (tuple, list)):
            for item in obj:
                _visit(item)
        elif isinstance(obj, dict):
            for val in obj.values():
                _visit(val)

    _visit(args)
    _visit(kwargs)
    return found


def _infer_op_and_dims(
    node: fx.Node,
    named_modules: dict[str, nn.Module],
    inferred_out_dim: dict[fx.Node, int],
    default_in_dim: int,
) -> tuple[str, int, int, int, int]:
    """Return (op_type, in_dim, out_dim, activation_id, is_residual) for one FX node."""
    if node.op == "placeholder":
        return "placeholder", default_in_dim, default_in_dim, 0, 0
    if node.op == "output":
        in_nodes = _extract_input_nodes(node.args, node.kwargs)
        dim = inferred_out_dim.get(in_nodes[0], 0) if in_nodes else 0
        return "output", dim, dim, 0, 0

    in_nodes = _extract_input_nodes(node.args, node.kwargs)
    prev_dim = inferred_out_dim.get(in_nodes[0], 0) if in_nodes else 0

    if node.op == "call_module":
        target = str(node.target)
        mod = named_modules.get(target)
        if isinstance(mod, Linear):
            return "linear", int(mod.in_features), int(mod.out_features), 0, 0
        if isinstance(mod, LayerNorm):
            d = int(mod.normalized_shape[0]) if mod.normalized_shape else prev_dim
            return "layernorm", d, d, 0, 0
        if isinstance(mod, RMSNorm):
            return "rmsnorm", int(mod.dim), int(mod.dim), 0, 0
        if isinstance(mod, GELU):
            return "gelu", prev_dim, prev_dim, ACTIVATION_TO_ID["gelu"], 0
        if isinstance(mod, SiLU):
            return "silu", prev_dim, prev_dim, ACTIVATION_TO_ID["silu"], 0
        if isinstance(mod, ResidualAdd):
            is_res = 1 if len(in_nodes) >= 2 else 0
            return "residual_add", prev_dim, prev_dim, 0, is_res
        return "other", prev_dim, prev_dim, 0, 0

    if node.op == "call_function":
        if node.target in (operator.add, torch.add):
            is_res = 1 if len(in_nodes) >= 2 else 0
            return "residual_add", prev_dim, prev_dim, 0, is_res
        if node.target in (operator.mul, torch.mul):
            return "mul", prev_dim, prev_dim, 0, 0
        return "other", prev_dim, prev_dim, 0, 0

    if node.op == "call_method":
        method_name = str(node.target)
        if method_name == "unflatten":
            # unflatten(-1, (num_tokens, token_dim)) -> token_dim is the last dim
            sizes = node.args[2] if len(node.args) >= 3 else ()
            out_d = int(sizes[-1]) if isinstance(sizes, (tuple, list)) and sizes else prev_dim
            return "reshape", prev_dim, out_d, 0, 0
        if method_name == "flatten":
            # Recover flattened dimension if parent came from an unflatten node
            out_d = prev_dim
            cur = in_nodes[0] if in_nodes else None
            seen: set[fx.Node] = set()
            while cur is not None and cur not in seen:
                seen.add(cur)
                if cur.op == "call_method" and str(cur.target) == "unflatten":
                    sizes = cur.args[2] if len(cur.args) >= 3 else ()
                    if isinstance(sizes, (tuple, list)) and len(sizes) == 2:
                        out_d = int(sizes[0]) * int(sizes[1])
                    break
                parents = _extract_input_nodes(cur.args, cur.kwargs)
                cur = parents[0] if parents else None
            return "reshape", prev_dim, out_d, 0, 0
        if method_name == "add":
            is_res = 1 if len(in_nodes) >= 2 else 0
            return "residual_add", prev_dim, prev_dim, 0, is_res
        if method_name == "mul":
            return "mul", prev_dim, prev_dim, 0, 0
        return "other", prev_dim, prev_dim, 0, 0

    return "other", prev_dim, prev_dim, 0, 0


def trace_to_dag(
    module: nn.Module,
    in_dim: int | None = None,
    *,
    use_primitive_tracer: bool = True,
) -> tuple[fx.GraphModule, DAGGraph]:
    """Trace an ``nn.Module`` with ``torch.fx`` and build a standardized DAGGraph.

    Args:
        module: PyTorch module built from MetaNN primitives.
        in_dim: Input feature dimension (auto-inferred from ``module.in_dim`` if omitted).
        use_primitive_tracer: If True, keep ``RMSNorm`` and ``ResidualAdd`` atomic.

    Returns:
        (traced_graph_module, dag_graph)
    """
    if in_dim is None:
        in_dim = int(getattr(module, "in_dim", 0))

    if use_primitive_tracer:
        tracer = PrimitiveTracer()
        graph = tracer.trace(module)
        gm = fx.GraphModule(module, graph)
    else:
        gm = fx.symbolic_trace(module)

    named_modules = dict(gm.named_modules())
    named_params = dict(gm.named_parameters())

    nodes = list(gm.graph.nodes)
    node_to_idx: dict[fx.Node, int] = {n: i for i, n in enumerate(nodes)}

    # Compute forward & reverse edges
    fwd_src: list[int] = []
    fwd_dst: list[int] = []
    inferred_out_dim: dict[fx.Node, int] = {}
    raw_rows: list[list[float]] = []
    node_names: list[str] = []
    node_ops: list[str] = []
    node_targets: list[str] = []
    node_param_names: dict[int, list[str]] = {}
    param_to_node: dict[str, int] = {}
    node_shapes: dict[int, tuple[int, int]] = {}

    # Compute longest-path topological depth for normalized depth_pos in [0, 1]
    depths: dict[fx.Node, int] = {}
    for n in nodes:
        parents = _extract_input_nodes(n.args, n.kwargs)
        d = 0 if not parents else max(depths.get(p, 0) for p in parents) + 1
        depths[n] = d
    max_depth = max(depths.values()) if depths else 1
    max_depth = max(max_depth, 1)

    for idx, node in enumerate(nodes):
        parents = _extract_input_nodes(node.args, node.kwargs)
        for p in parents:
            if p in node_to_idx:
                fwd_src.append(node_to_idx[p])
                fwd_dst.append(idx)

        op_type, d_in, d_out, act_id, is_res = _infer_op_and_dims(
            node, named_modules, inferred_out_dim, in_dim
        )
        inferred_out_dim[node] = d_out
        depth_pos = float(depths[node]) / float(max_depth)

        raw_rows.append(
            [
                float(OP_TYPE_TO_ID[op_type]),
                float(d_in),
                float(d_out),
                float(act_id),
                float(is_res),
                depth_pos,
            ]
        )
        node_names.append(node.name)
        node_ops.append(op_type)
        node_targets.append(str(node.target) if node.op == "call_module" else "")
        node_shapes[idx] = (d_in, d_out)

        # Map module parameters directly to this DAG node
        if node.op == "call_module":
            prefix = f"{node.target}."
            matched = [pn for pn in named_params if pn.startswith(prefix)]
            # Avoid matching nested child modules if a non-leaf node somehow appears
            direct = [pn for pn in matched if "." not in pn[len(prefix) :]]
            if direct:
                node_param_names[idx] = sorted(direct)
                for pn in direct:
                    param_to_node[pn] = idx

    node_features = torch.tensor(raw_rows, dtype=torch.float32)
    if fwd_src:
        edge_index_fwd = torch.tensor([fwd_src, fwd_dst], dtype=torch.long)
        edge_index_rev = torch.tensor([fwd_dst, fwd_src], dtype=torch.long)
    else:
        edge_index_fwd = torch.zeros((2, 0), dtype=torch.long)
        edge_index_rev = torch.zeros((2, 0), dtype=torch.long)

    dag = DAGGraph(
        node_features=node_features,
        edge_index_fwd=edge_index_fwd,
        edge_index_rev=edge_index_rev,
        node_names=node_names,
        node_ops=node_ops,
        node_targets=node_targets,
        node_param_names=node_param_names,
        param_to_node=param_to_node,
        node_shapes=node_shapes,
    )
    return gm, dag
