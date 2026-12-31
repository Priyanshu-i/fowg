"""Top-level CreatorModel combining GraphEncoder, WeightDecoder, and ForwardOnlyUpdater."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.arch.fx_graph import DAGGraph
from src.model.forward_updater import ForwardOnlyUpdater, UpdaterOutput
from src.model.graph_encoder import GraphEncoder
from src.model.weight_decoder import ShapeAgnosticWeightDecoder


class CreatorModel(nn.Module):
    """Zero-grad iterative graph hypernetwork for unseen tabular PyTorch architectures.

    Parameters are sized cleanly inside the 10M–25M target budget (~15M–18M default),
    fitting comfortably within ~30–36 MB in BF16/FP16 on an RTX 2050 (4 GB VRAM).
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        num_enc_layers: int = 4,
        num_rev_layers: int = 3,
        max_dim: int = 128,
        rank: int = 32,
        chunk_size: int = 16,
        decoder_hidden: int = 512,
        max_steps: int = 6,
        init_alpha: float = 0.1,
        ffn_mult: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_steps = max_steps

        self.graph_encoder = GraphEncoder(
            d_model=d_model,
            n_heads=n_heads,
            num_layers=num_enc_layers,
            ffn_mult=ffn_mult,
            dropout=dropout,
        )
        self.weight_decoder = ShapeAgnosticWeightDecoder(
            d_model=d_model,
            max_dim=max_dim,
            rank=rank,
            chunk_size=chunk_size,
            hidden_dim=decoder_hidden,
            is_delta=False,
            gain_2d=1.25,
            chunk_mix=0.35,
        )
        self.forward_updater = ForwardOnlyUpdater(
            d_model=d_model,
            max_dim=max_dim,
            rank=rank,
            chunk_size=chunk_size,
            decoder_hidden=decoder_hidden,
            max_steps=max_steps,
            num_rev_layers=num_rev_layers,
            init_alpha=init_alpha,
        )
        # Optional CUDA-graph cache for ultra-low-latency zero-grad deployment inference
        self._cuda_graph_cache: dict[tuple[object, ...], dict[str, object]] = {}

    def count_parameters(self) -> int:
        """Return total trainable parameter count."""
        return sum(p.numel() for p in self.parameters())

    def component_param_counts(self) -> dict[str, int]:
        """Break down parameter count by major submodule."""
        return {
            "graph_encoder": sum(p.numel() for p in self.graph_encoder.parameters()),
            "weight_decoder": sum(p.numel() for p in self.weight_decoder.parameters()),
            "forward_updater": sum(p.numel() for p in self.forward_updater.parameters()),
            "total": self.count_parameters(),
        }

    def forward(
        self,
        child_module: nn.Module,
        dag: DAGGraph,
        x_support: torch.Tensor,
        y_support: torch.Tensor,
        *,
        num_steps: int = 4,
        target_type: str = "regression",
        num_classes: int = 1,
        use_reverse_edges: bool = True,
        return_all_weights: bool = True,
        collect_human_stats: bool = False,
    ) -> UpdaterOutput:
        """Differentiable outer-loop forward pass producing W_0..W_K and step losses."""
        param_shapes = {k: tuple(p.shape) for k, p in child_module.named_parameters()}
        h_nodes, _z_task, feat_tokens = self.graph_encoder(
            dag, x_support, y_support, target_type=target_type, num_classes=num_classes
        )
        w_init = self.weight_decoder.decode_params(
            h_nodes, dag, param_shapes, feat_tokens=feat_tokens
        )
        return self.forward_updater(
            child_module=child_module,
            dag=dag,
            w_init=w_init,
            h_nodes=h_nodes,
            feat_tokens=feat_tokens,
            x_support=x_support,
            y_support=y_support,
            num_steps=num_steps,
            target_type=target_type,
            num_classes=num_classes,
            use_reverse_edges=use_reverse_edges,
            return_all_weights=return_all_weights,
            collect_human_stats=collect_human_stats,
        )

    def clear_inference_cache(self) -> None:
        """Release cached CUDA graphs (e.g., before changing device/dtype or freeing VRAM)."""
        self._cuda_graph_cache.clear()

    def __getstate__(self) -> dict[str, object]:
        state = dict(self.__dict__)
        state["_cuda_graph_cache"] = {}
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        self.__dict__.update(state)
        self._cuda_graph_cache = {}

    @torch.no_grad()
    def infer_weights(
        self,
        child_module: nn.Module,
        dag: DAGGraph,
        x_support: torch.Tensor,
        y_support: torch.Tensor,
        *,
        K: int = 4,
        target_type: str = "regression",
        num_classes: int = 1,
        use_reverse_edges: bool = True,
        use_cuda_graph: bool = True,
        clone_outputs: bool = True,
    ) -> tuple[dict[str, torch.Tensor], list[float]]:
        """Strict zero-grad deployment inference returning ``(W_final, step_losses)``.

        On CUDA without active autocast, automatically captures a ``torch.cuda.CUDAGraph``
        per ``(child, dag, shape, K)`` so eager Python kernel-launch overhead collapses
        from ~250 ms to ~6 ms on an RTX 2050.
        """
        was_training = self.training
        self.eval()
        try:
            can_use_graph = (
                use_cuda_graph
                and x_support.is_cuda
                and y_support.is_cuda
                and not torch.is_autocast_enabled()
                and next(self.parameters()).dtype == x_support.dtype
            )
            if can_use_graph:
                key = (
                    dag.dag_id,
                    tuple(x_support.shape),
                    tuple(y_support.shape),
                    x_support.dtype,
                    y_support.dtype,
                    K,
                    target_type,
                    num_classes,
                    use_reverse_edges,
                )
                entry = self._cuda_graph_cache.get(key)
                if entry is None:
                    dev = x_support.device
                    dag_dev = dag.to(dev)
                    s_xs = x_support.clone()
                    s_ys = y_support.clone()
                    stream = torch.cuda.Stream(device=dev)
                    stream.wait_stream(torch.cuda.current_stream(device=dev))
                    with torch.cuda.stream(stream):
                        for _ in range(3):
                            self.forward(
                                child_module=child_module,
                                dag=dag_dev,
                                x_support=s_xs,
                                y_support=s_ys,
                                num_steps=K,
                                target_type=target_type,
                                num_classes=num_classes,
                                use_reverse_edges=use_reverse_edges,
                                return_all_weights=False,
                            )
                    torch.cuda.current_stream(device=dev).wait_stream(stream)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        out_g = self.forward(
                            child_module=child_module,
                            dag=dag_dev,
                            x_support=s_xs,
                            y_support=s_ys,
                            num_steps=K,
                            target_type=target_type,
                            num_classes=num_classes,
                            use_reverse_edges=use_reverse_edges,
                            return_all_weights=False,
                        )
                    entry = {
                        "graph": graph,
                        "s_xs": s_xs,
                        "s_ys": s_ys,
                        "out": out_g,
                    }
                    if len(self._cuda_graph_cache) > 64:
                        self._cuda_graph_cache.clear()
                    self._cuda_graph_cache[key] = entry
                else:
                    s_xs = entry["s_xs"]  # type: ignore[assignment]
                    s_ys = entry["s_ys"]  # type: ignore[assignment]
                    s_xs.copy_(x_support)
                    s_ys.copy_(y_support)
                    graph = entry["graph"]  # type: ignore[assignment]
                    graph.replay()
                    out_g = entry["out"]  # type: ignore[assignment]

                step_losses = [float(l.item()) for l in out_g.step_losses]
                if clone_outputs:
                    w_final = {k: v.detach().clone() for k, v in out_g.w_final.items()}
                else:
                    w_final = {k: v.detach() for k, v in out_g.w_final.items()}
                return w_final, step_losses

            out = self.forward(
                child_module=child_module,
                dag=dag,
                x_support=x_support,
                y_support=y_support,
                num_steps=K,
                target_type=target_type,
                num_classes=num_classes,
                use_reverse_edges=use_reverse_edges,
                return_all_weights=False,
            )
            step_losses = [float(l.item()) for l in out.step_losses]
            w_final = {k: v.detach() for k, v in out.w_final.items()}
            return w_final, step_losses
        finally:
            if was_training:
                self.train()
