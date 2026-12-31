"""Forward-only iterative weight updater using reverse-edge error message passing.

At every step t = 0 .. K-1:
  1. Executes ``torch.func.functional_call(child_module, W_t, (x_support,))``
     with lightweight forward hooks capturing per-layer activation summaries
     ``(mean, std, dead_neuron_frac, l2_rms, max_abs, neg_frac)`` — strictly
     computed inside ``torch.no_grad()`` / detached to avoid 2nd-order VRAM blowup.
  2. Computes output residual ``E_t = Y_hat_sup - Y_support`` (probability residual
     for binary/multiclass classification) and first-order zero-grad feature-error
     correlations ``E_t^T @ X_support / N``.
  3. Injects ``E_t`` into output DAG node(s), layer stats into leaf nodes, and runs
     reverse-edge message passing along ``edge_index_rev``.
  4. Decodes damped weight update ``W_{t+1} = W_t + alpha_t * Delta W_t``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

from src.arch.fx_graph import DAGGraph
from src.model.graph_encoder import format_target_tensor
from src.model.weight_decoder import ShapeAgnosticWeightDecoder

ACT_STAT_DIM = 6
ERR_STAT_DIM = 16


def compute_task_loss(
    logits: torch.Tensor,
    y_true: torch.Tensor,
    target_type: str = "regression",
) -> torch.Tensor:
    """Compute scalar task loss matching the dataset target_type."""
    if target_type == "regression":
        y = y_true.to(device=logits.device, dtype=logits.dtype)
        if y.ndim == 1:
            y = y.unsqueeze(-1)
        return F.mse_loss(logits, y)
    if target_type == "binary":
        y = y_true.to(device=logits.device, dtype=logits.dtype)
        if y.ndim == 1:
            y = y.unsqueeze(-1)
        return F.binary_cross_entropy_with_logits(logits, y)
    if target_type == "multiclass":
        return F.cross_entropy(logits, y_true.long().to(logits.device))
    raise ValueError(f"Unsupported target_type: {target_type!r}")


def _compute_residual_and_stats(
    y_hat: torch.Tensor,
    y_true: torch.Tensor,
    x_support: torch.Tensor,
    target_type: str,
    num_classes: int,
    step_loss: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute detached output error summary [16] and feature-error corr [F, 2].

    Uses float32 only when input is float16 (to prevent overflow); bfloat16 has
    full float32 dynamic range so staying native avoids ~100+ extra cast kernels.
    """
    with torch.no_grad():
        work_dtype = torch.float32 if y_hat.dtype == torch.float16 else y_hat.dtype
        yh = y_hat.detach().to(work_dtype)
        if target_type == "binary":
            pred = torch.sigmoid(yh)
            yt = y_true.reshape_as(yh).to(work_dtype) if y_true.ndim == yh.ndim else y_true.unsqueeze(-1).to(work_dtype)
        elif target_type == "multiclass":
            pred = F.softmax(yh, dim=-1)
            yt = F.one_hot(y_true.long(), num_classes=yh.shape[-1]).to(work_dtype)
        else:
            pred = yh
            yt = y_true.reshape_as(yh).to(work_dtype) if y_true.ndim == yh.ndim else y_true.unsqueeze(-1).to(work_dtype)

        err = (pred - yt).clamp(-10.0, 10.0)
        err_flat = err.reshape(-1)
        pred_flat = pred.reshape(-1)
        yt_flat = yt.reshape(-1)

        e_var, e_mean = torch.var_mean(err_flat, unbiased=False)
        p_var, p_mean = torch.var_mean(pred_flat, unbiased=False)
        y_var, y_mean = torch.var_mean(yt_flat, unbiased=False)
        e_std = e_var.sqrt()
        p_std = p_var.sqrt()
        y_std = y_var.sqrt()
        e_rmse = (e_var + e_mean * e_mean).sqrt()
        e_abs = err_flat.abs()
        e_mae = e_abs.mean()
        e_max = e_abs.amax()
        e_pos_frac = (err_flat > 0).to(work_dtype).mean()
        zero_res_frac = (e_abs < 0.05).to(work_dtype).mean()
        err_sign_mag = err_flat.sign().mean()
        cov_py = ((pred_flat - p_mean) * (yt_flat - y_mean)).mean()
        cos_py = (cov_py / (p_std * y_std).clamp(min=1e-6)).clamp(-1.0, 1.0)
        inv_ys = 1.0 / y_std.clamp(min=1e-4)
        loss_log = torch.log1p(step_loss.detach().to(work_dtype).clamp(min=0.0, max=1e4)) * 0.2

        err_summary = torch.stack(
            (
                e_mean * 0.333,
                e_std * 0.333,
                e_mae * 0.333,
                e_rmse * 0.333,
                e_max * 0.2,
                e_pos_frac,
                p_mean.clamp(-10.0, 10.0) * 0.333,
                p_std.clamp(0.0, 10.0) * 0.333,
                y_mean * 0.333,
                y_std * 0.333,
                cos_py,
                (p_std * inv_ys).clamp(0.0, 10.0) * 0.333,
                (e_rmse * inv_ys).clamp(0.0, 10.0) * 0.333,
                err_sign_mag,
                loss_log,
                zero_res_frac,
            )
        )

        xs = x_support.detach().to(work_dtype)
        feat_err_corr = (xs.T @ err) * (1.0 / max(xs.shape[0], 1))
        feat_err_l2 = feat_err_corr.pow(2).mean(dim=-1).sqrt().clamp(0.0, 5.0)
        feat_err_signed = feat_err_corr.mean(dim=-1).clamp(-5.0, 5.0)
        feat_err_signal = torch.stack((feat_err_signed, feat_err_l2), dim=-1)

        return err_summary, feat_err_signal


def _summarize_activation(tensor: torch.Tensor) -> torch.Tensor:
    """Fast detached 6-dim activation summary staying native in BF16/FP32."""
    with torch.no_grad():
        work_dtype = torch.float32 if tensor.dtype == torch.float16 else tensor.dtype
        a = tensor.detach().to(work_dtype)
        var, mean = torch.var_mean(a, unbiased=False)
        std = var.sqrt().clamp(0.0, 20.0) * 0.2
        rms = (var + mean * mean).sqrt().clamp(0.0, 20.0) * 0.2
        mean_s = mean.clamp(-20.0, 20.0) * 0.2
        a_abs = a.abs()
        if a.ndim >= 2:
            dead_frac = (a_abs.reshape(-1, a.shape[-1]).mean(dim=0) < 1e-2).to(work_dtype).mean()
        else:
            dead_frac = (a_abs < 1e-2).to(work_dtype).mean()
        max_abs = a_abs.amax().clamp(0.0, 50.0) * 0.1
        neg_frac = (a < 0.0).to(work_dtype).mean()
        return torch.stack((mean_s, std, dead_frac, rms, max_abs, neg_frac))


class _ReverseMessageLayer(nn.Module):
    """Reverse-edge message passing layer carrying output residuals back to earlier layers."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.msg_rev = nn.Linear(d_model, d_model)
        self.msg_self = nn.Linear(d_model, d_model)
        self.gate = nn.Linear(d_model * 2, d_model)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(
        self,
        h: torch.Tensor,
        edge_index_rev: torch.Tensor,
        use_reverse_edges: bool = True,
    ) -> torch.Tensor:
        hn = self.norm(h)
        self_out = self.msg_self(hn)
        msg_dtype = self_out.dtype
        if use_reverse_edges and edge_index_rev.shape[1] > 0:
            n_nodes = h.shape[0]
            src_r, dst_r = edge_index_rev[0], edge_index_rev[1]
            m_r = self.msg_rev(hn[src_r]).to(dtype=msg_dtype)
            agg = hn.new_zeros(hn.shape, dtype=msg_dtype)
            agg.index_add_(0, dst_r, m_r)
            deg = hn.new_zeros(n_nodes, dtype=msg_dtype)
            deg.index_add_(0, dst_r, torch.ones_like(dst_r, dtype=msg_dtype))
            agg = agg / deg.clamp(min=1.0).unsqueeze(-1)
            msg = self_out + agg
        else:
            msg = self_out
        g = torch.sigmoid(self.gate(torch.cat([hn.to(msg_dtype), msg], dim=-1)))
        h = h + (g * msg).to(h.dtype)
        h = h + self.ffn(self.ffn_norm(h))
        return h


@dataclass
class UpdaterOutput:
    """Structured output returned by ``ForwardOnlyUpdater.forward``."""

    w_final: dict[str, torch.Tensor]
    weights_per_step: list[dict[str, torch.Tensor]] = field(default_factory=list)
    step_losses: list[torch.Tensor] = field(default_factory=list)
    delta_l2_per_step: list[torch.Tensor] = field(default_factory=list)
    act_stats_per_step: list[dict[str, dict[str, float]]] = field(default_factory=list)


class ForwardOnlyUpdater(nn.Module):
    """Iterative forward-only weight refinement loop using reverse DAG message passing."""

    def __init__(
        self,
        d_model: int = 256,
        max_dim: int = 128,
        rank: int = 32,
        chunk_size: int = 16,
        decoder_hidden: int = 512,
        max_steps: int = 6,
        num_rev_layers: int = 3,
        init_alpha: float = 0.02,
        max_fb_c: int = 8,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_dim = max_dim
        self.max_steps = max_steps
        self.max_fb_c = max_fb_c

        self.act_stat_proj = nn.Sequential(
            nn.Linear(ACT_STAT_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.err_proj = nn.Sequential(
            nn.Linear(ERR_STAT_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.feat_err_proj = nn.Sequential(
            nn.Linear(2, d_model),
            nn.GELU(),
        )
        self.step_emb = nn.Embedding(max_steps, d_model)
        self.register_buffer(
            "_step_ids", torch.arange(max_steps, dtype=torch.long), persistent=False
        )

        self.rev_layers = nn.ModuleList(
            [_ReverseMessageLayer(d_model) for _ in range(num_rev_layers)]
        )
        self.state_norm = nn.LayerNorm(d_model)

        # Forward-only meta-learned Direct Feedback Alignment (NO W^T / NO .backward()!)
        # Synthesizes per-layer feedback matrices B_l [out_dim, C] and adaptive step sizes eta_l
        self.fb_head = nn.Linear(d_model, max_dim * max_fb_c)
        self.eta_w_head = nn.Linear(d_model, 1)
        self.eta_b_head = nn.Linear(d_model, 1)
        self.head_eta_w = nn.Parameter(torch.full((max_steps,), 0.25))
        self.head_eta_b = nn.Parameter(torch.full((max_steps,), 0.25))
        nn.init.normal_(self.fb_head.weight, mean=0.0, std=1.0 / math.sqrt(d_model))
        nn.init.zeros_(self.fb_head.bias)
        nn.init.zeros_(self.eta_w_head.weight)
        nn.init.constant_(self.eta_w_head.bias, -2.5)  # softplus(-2.5) ~ 0.08
        nn.init.zeros_(self.eta_b_head.weight)
        nn.init.constant_(self.eta_b_head.bias, -2.5)

        # Dedicated delta weight decoder (separate from W_0 decoder)
        self.delta_decoder = ShapeAgnosticWeightDecoder(
            d_model=d_model,
            max_dim=max_dim,
            rank=rank,
            chunk_size=chunk_size,
            hidden_dim=decoder_hidden,
            is_delta=True,
            gain_2d=1.0,
            chunk_mix=0.35,
        )

        # Learnable per-step damping scalars initialized small for stable additive residual
        self.alphas = nn.Parameter(torch.full((max_steps,), float(init_alpha)))
        self._head_node_cache: dict[int, int | None] = {}

    def _run_child_with_stats(
        self,
        child_module: nn.Module,
        params: dict[str, torch.Tensor],
        dag: DAGGraph,
        x_support: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor], dict[str, dict[str, float]]]:
        """Execute functional_call and capture detached per-node activation summaries."""
        target_to_nodes: dict[str, list[int]] = {}
        for idx, target in enumerate(dag.node_targets):
            if target:
                target_to_nodes.setdefault(target, []).append(idx)

        named_mods = dict(child_module.named_modules())
        node_stats: dict[int, torch.Tensor] = {}
        human_stats: dict[str, dict[str, float]] = {}
        handles: list[Any] = []

        def _make_hook(t_name: str, node_idxs: list[int]):
            def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                if not isinstance(out, torch.Tensor):
                    return
                s = _summarize_activation(out)
                for n_idx in node_idxs:
                    node_stats[n_idx] = s
                human_stats[t_name] = {
                    "mean": float(s[0].item() * 5.0),
                    "std": float(s[1].item() * 5.0),
                    "dead_frac": float(s[2].item()),
                }

            return _hook

        try:
            for t_name, node_idxs in target_to_nodes.items():
                mod = named_mods.get(t_name)
                if mod is not None:
                    handles.append(mod.register_forward_hook(_make_hook(t_name, node_idxs)))
            y_hat = functional_call(child_module, params, (x_support,))
        finally:
            for h in handles:
                h.remove()

        return y_hat, node_stats, human_stats

    def forward(
        self,
        child_module: nn.Module,
        dag: DAGGraph,
        w_init: dict[str, torch.Tensor],
        h_nodes: torch.Tensor,
        feat_tokens: torch.Tensor,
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
        """Run K forward-only refinement steps starting from W_0 (zero blocking hook syncs)."""
        device = h_nodes.device
        dtype = h_nodes.dtype
        edge_rev = dag.edge_index_rev.to(device)
        param_shapes = {k: tuple(v.shape) for k, v in w_init.items()}
        child_dtype = next(iter(w_init.values())).dtype
        x_sup = x_support.to(device=device, dtype=child_dtype)
        y_sup = y_support.to(device=device)

        output_node_idxs = [i for i, op in enumerate(dag.node_ops) if op == "output"]
        input_node_idxs = [i for i, op in enumerate(dag.node_ops) if op == "placeholder"]
        if not output_node_idxs:
            output_node_idxs = [dag.num_nodes - 1]

        # Identify the final output Linear node (cached by dag_id so CUDA Graph capture never calls .item())
        linear_nodes = [i for i, op in enumerate(dag.node_ops) if op == "linear"]
        if dag.dag_id in self._head_node_cache:
            head_linear_node = self._head_node_cache[dag.dag_id]
        else:
            head_linear_node = (
                max(linear_nodes, key=lambda idx: float(dag.node_features[idx, 5].item()))
                if linear_nodes
                else None
            )
            if len(self._head_node_cache) > 2048:
                self._head_node_cache.clear()
            self._head_node_cache[dag.dag_id] = head_linear_node
        linear_node_set = set(linear_nodes)

        # Register hooks ONCE for the entire K-step loop
        target_to_nodes: dict[str, list[int]] = {}
        for idx, target in enumerate(dag.node_targets):
            if target:
                target_to_nodes.setdefault(target, []).append(idx)
        named_mods = dict(child_module.named_modules())
        stat_holder: list[torch.Tensor | None] = [None]
        # Detached (input, output) activation caches strictly for Linear leaves
        lin_io_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        human_stats_cur: dict[str, dict[str, float]] = {}
        handles: list[Any] = []

        def _make_hook(t_name: str, node_idxs: list[int]):
            is_lin = any(ni in linear_node_set for ni in node_idxs)

            def _hook(_mod: nn.Module, inp: Any, out: Any) -> None:
                if not isinstance(out, torch.Tensor):
                    return
                cur_mat = stat_holder[0]
                if cur_mat is None and not collect_human_stats:
                    return
                s = _summarize_activation(out)
                if cur_mat is not None:
                    s_cast = s.to(dtype=dtype)
                    for n_idx in node_idxs:
                        cur_mat[n_idx] = s_cast
                    if is_lin and inp and isinstance(inp[0], torch.Tensor):
                        x_det = inp[0].detach()
                        o_det = out.detach()
                        for n_idx in node_idxs:
                            if n_idx in linear_node_set:
                                lin_io_cache[n_idx] = (x_det, o_det)
                if collect_human_stats:
                    human_stats_cur[t_name] = {
                        "mean": float(s[0].item() * 5.0),
                        "std": float(s[1].item() * 5.0),
                        "dead_frac": float(s[2].item()),
                    }

            return _hook

        w_cur = w_init
        h_state = h_nodes
        weights_per_step: list[dict[str, torch.Tensor]] = [w_cur] if return_all_weights else []
        step_losses: list[torch.Tensor] = []
        delta_l2_per_step: list[torch.Tensor] = []
        act_stats_per_step: list[dict[str, dict[str, float]]] = []
        k_steps = min(num_steps, self.max_steps)

        try:
            for t_name, node_idxs in target_to_nodes.items():
                mod = named_mods.get(t_name)
                if mod is not None:
                    handles.append(mod.register_forward_hook(_make_hook(t_name, node_idxs)))

            for t in range(k_steps):
                # Fresh detached buffer per step so autograd never sees in-place mutation
                stat_mat = torch.zeros(
                    (dag.num_nodes, ACT_STAT_DIM), device=device, dtype=dtype
                )
                stat_holder[0] = stat_mat
                lin_io_cache.clear()
                if collect_human_stats:
                    human_stats_cur = {}

                # 1. Pure forward pass via functional_call + detached activation stats
                y_hat = functional_call(child_module, w_cur, (x_sup,))
                loss_t = compute_task_loss(y_hat, y_sup, target_type=target_type)
                step_losses.append(loss_t)
                if collect_human_stats:
                    act_stats_per_step.append(human_stats_cur)

                # 2. Compute detached output residual E_t [B_sup, C] + summaries
                with torch.no_grad():
                    if target_type == "binary":
                        pred_t = torch.sigmoid(y_hat.detach())
                        yt_t = (
                            y_sup.reshape_as(pred_t)
                            if y_sup.ndim == pred_t.ndim
                            else y_sup.unsqueeze(-1)
                        ).to(dtype=pred_t.dtype)
                    elif target_type == "multiclass":
                        pred_t = F.softmax(y_hat.detach(), dim=-1)
                        yt_t = F.one_hot(y_sup.long(), num_classes=pred_t.shape[-1]).to(
                            dtype=pred_t.dtype
                        )
                    else:
                        pred_t = y_hat.detach()
                        yt_t = (
                            y_sup.reshape_as(pred_t)
                            if y_sup.ndim == pred_t.ndim
                            else y_sup.unsqueeze(-1)
                        ).to(dtype=pred_t.dtype)
                    e_mat = (pred_t - yt_t).clamp(-10.0, 10.0)  # [B_sup, C]

                err_summary, feat_err_sig = _compute_residual_and_stats(
                    y_hat, y_sup, x_sup, target_type, num_classes, loss_t
                )
                err_vec = self.err_proj(err_summary.to(dtype=dtype))
                fe_emb = self.feat_err_proj(feat_err_sig.to(dtype=dtype))
                updated_feat_tokens = feat_tokens + fe_emb

                # 3. Inject activation stats, step embedding, and residual signals
                step_vec = self.step_emb(self._step_ids[t])
                h_in = h_state + self.act_stat_proj(stat_mat) + step_vec.unsqueeze(0)

                err_inject = torch.zeros_like(h_in)
                for oi in output_node_idxs:
                    err_inject[oi] = err_vec
                if input_node_idxs:
                    fe_pool = fe_emb.mean(dim=0)
                    for ii in input_node_idxs:
                        err_inject[ii] = err_inject[ii] + fe_pool
                h_in = h_in + err_inject

                # 4. Propagate error signals backward along reverse DAG edges
                h_prop = h_in
                for layer in self.rev_layers:
                    h_prop = layer(h_prop, edge_rev, use_reverse_edges=use_reverse_edges)
                h_state = self.state_norm(h_prop)

                # 5. Decode damped additive hypernetwork delta Delta W_t^hyper
                delta_w = self.delta_decoder.decode_params(
                    h_state, dag, param_shapes, feat_tokens=updated_feat_tokens
                )
                alpha_t = self.alphas[t].to(dtype=child_dtype).clamp(-1.0, 1.0)
                eta_head_w_t = F.softplus(self.head_eta_w[t]).to(dtype=child_dtype).clamp(0.0, 2.0)
                eta_head_b_t = F.softplus(self.head_eta_b[t]).to(dtype=child_dtype).clamp(0.0, 2.0)

                # 6. Synthesize pure forward-only Direct Feedback Alignment updates (NO W^T!)
                c_out = e_mat.shape[-1]
                inv_b = 1.0 / max(e_mat.shape[0], 1)
                e_cast = e_mat.to(dtype=dtype)

                # Precompute per-node step sizes for all Linear nodes
                dfa_updates: dict[str, torch.Tensor] = {}
                for n_idx in linear_nodes:
                    io_pair = lin_io_cache.get(n_idx)
                    if io_pair is None:
                        continue
                    a_in, a_out = io_pair
                    a_in_f = a_in.reshape(-1, a_in.shape[-1]).to(dtype=dtype)
                    a_out_f = a_out.reshape(-1, a_out.shape[-1]).to(dtype=dtype)
                    if a_in_f.shape[0] != e_cast.shape[0]:
                        continue
                    out_d = a_out_f.shape[-1]
                    in_d = a_in_f.shape[-1]

                    is_head = (head_linear_node is not None and n_idx == head_linear_node and out_d == c_out)
                    if is_head:
                        # Exact output-layer residual correlation (zero .backward()!)
                        g_w = (e_cast.T @ a_in_f) * inv_b  # [C, in_d]
                        g_b = e_cast.mean(dim=0)  # [C]
                        # True normalized LMS denominator: mean squared norm ||a_in||^2 + damping
                        # guarantees strictly contractive head updates for ANY layer width 16..128
                        feat_energy = (a_in_f.pow(2).sum(dim=-1).mean() + 0.5).clamp(min=0.5)
                        upd_w = -eta_head_w_t * (g_w / feat_energy).to(dtype=child_dtype)
                        upd_b = -eta_head_b_t * g_b.to(dtype=child_dtype)
                    elif use_reverse_edges:
                        # Meta-learned Direct Feedback Alignment: Creator generates B_l [out_d, C]
                        # from reverse-edge DAG node state h_state[n_idx] (never reads W^T!)
                        hn = h_state[n_idx]
                        b_full = self.fb_head(hn).view(self.max_dim, self.max_fb_c)
                        if out_d <= self.max_dim:
                            b_rows = b_full[:out_d]
                        else:
                            b_rows = b_full.repeat(math.ceil(out_d / self.max_dim), 1)[:out_d]
                        if c_out <= self.max_fb_c:
                            b_l = b_rows[:, :c_out]
                        else:
                            b_l = b_rows.repeat(1, math.ceil(c_out / self.max_fb_c))[:, :c_out]
                        b_rms = b_l.pow(2).mean().sqrt().clamp(min=1e-4)
                        b_l = b_l / (b_rms * math.sqrt(max(c_out, 1)))

                        # Propagate residual through synthesized feedback matrix B_l
                        e_l = (e_cast @ b_l.T)  # [B_sup, out_d]
                        g_w = (e_l.T @ a_in_f) * inv_b  # [out_d, in_d]
                        g_b = e_l.mean(dim=0)
                        g_rms = g_w.pow(2).mean().sqrt().clamp(min=1e-4)
                        gb_rms = g_b.pow(2).mean().sqrt().clamp(min=1e-4)
                        eta_w = (
                            F.softplus(self.eta_w_head(hn)).squeeze(-1).clamp(0.0, 0.5)
                            / math.sqrt(max(in_d, 1))
                        )
                        eta_b = F.softplus(self.eta_b_head(hn)).squeeze(-1).clamp(0.0, 0.2)
                        upd_w = (-eta_w * (g_w / g_rms)).to(dtype=child_dtype)
                        upd_b = (-eta_b * (g_b / gb_rms)).to(dtype=child_dtype)
                    else:
                        continue

                    for pn in dag.node_param_names.get(n_idx, []):
                        if pn.endswith(".weight") and pn in w_cur and w_cur[pn].shape == upd_w.shape:
                            dfa_updates[pn] = upd_w
                        elif pn.endswith(".bias") and pn in w_cur and w_cur[pn].shape == upd_b.shape:
                            dfa_updates[pn] = upd_b

                w_next: dict[str, torch.Tensor] = {}
                sq_sum = torch.zeros((), device=device, dtype=torch.float32)
                for pname, w_old in w_cur.items():
                    dw_hyper = alpha_t * delta_w[pname].to(dtype=w_old.dtype)
                    dw_total = dw_hyper + dfa_updates[pname] if pname in dfa_updates else dw_hyper
                    sq_sum = sq_sum + dw_total.float().pow(2).sum()
                    w_next[pname] = w_old + dw_total

                delta_l2_per_step.append(sq_sum)
                w_cur = w_next
                if return_all_weights:
                    weights_per_step.append(w_cur)

            # Final loss at W_K (disable stat writes so step K-1's stat_mat is never mutated!)
            stat_holder[0] = None
            if collect_human_stats:
                human_stats_cur = {}
            y_final = functional_call(child_module, w_cur, (x_sup,))
            step_losses.append(compute_task_loss(y_final, y_sup, target_type=target_type))
            if collect_human_stats:
                act_stats_per_step.append(human_stats_cur)
        finally:
            for h in handles:
                h.remove()

        return UpdaterOutput(
            w_final=w_cur,
            weights_per_step=weights_per_step,
            step_losses=step_losses,
            delta_l2_per_step=delta_l2_per_step,
            act_stats_per_step=act_stats_per_step,
        )
