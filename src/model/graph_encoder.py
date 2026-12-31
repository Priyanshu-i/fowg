"""Bidirectional Graphormer encoder & permutation-invariant Task Context Encoder.

Encodes:
1. Support set ``(X_support, Y_support)`` of variable feature count ``F`` and
   target width ``C`` into:
   - Global task context vector ``z_task`` [d_model]
   - Per-feature context tokens ``feat_tokens`` [F, d_model]
2. ``torch.fx`` Computation DAG (``node_features [N, 6]``, ``edge_index_fwd``,
   ``edge_index_rev``) into contextualized node embeddings ``h_nodes [N, d_model]``.
"""

from __future__ import annotations

import math
from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.arch.fx_graph import DAGGraph, OP_TYPE_TO_ID


def _safe_pearson_abs_stats(
    x_sup: torch.Tensor,
    y_float: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-feature summary + 8-bin E[Y|X_j] profile [F, 24] and global y stats [16].

    All computations run in float32 to prevent BF16 underflow/overflow.
    """
    x = x_sup.detach().float()
    y = y_float.detach().float()
    if y.ndim == 1:
        y = y.unsqueeze(-1)
    n_sup, f_dim = x.shape
    c_dim = y.shape[-1]

    # Per-feature distributional stats [F]
    x_mean = x.mean(dim=0)
    x_centered = x - x_mean.unsqueeze(0)
    x_std = x_centered.pow(2).mean(dim=0).sqrt().clamp(min=1e-6)
    x_min = x.min(dim=0).values
    x_max = x.max(dim=0).values

    # Single sort gives both quartiles AND 8-bin nonlinear conditional profile E[Y | X_j]
    y_mean = y.mean(dim=0, keepdim=True)
    y_centered = y - y_mean
    y_std = y_centered.pow(2).mean(dim=0, keepdim=True).sqrt().clamp(min=1e-6)
    y_norm = y_centered / y_std
    y_scalar = y_norm.mean(dim=-1)  # [N]

    n_bins = 8
    if n_sup >= n_bins:
        x_sorted, sort_idx = torch.sort(x, dim=0)
        q25 = x_sorted[n_sup // 4]
        q50 = x_sorted[n_sup // 2]
        q75 = x_sorted[(3 * n_sup) // 4]
        usable = (n_sup // n_bins) * n_bins
        y_sorted = y_scalar[sort_idx[:usable]].view(n_bins, n_sup // n_bins, f_dim)
        bin_profile = y_sorted.mean(dim=1).T.clamp(-3.0, 3.0) / 3.0  # [F, 8]
    elif n_sup >= 4:
        x_sorted = torch.sort(x, dim=0).values
        q25 = x_sorted[n_sup // 4]
        q50 = x_sorted[n_sup // 2]
        q75 = x_sorted[(3 * n_sup) // 4]
        bin_profile = torch.zeros((f_dim, n_bins), device=x.device, dtype=torch.float32)
    else:
        q25, q50, q75 = x_min, x_mean, x_max
        bin_profile = torch.zeros((f_dim, n_bins), device=x.device, dtype=torch.float32)

    # Skewness proxy & sparsity
    x_norm = x_centered / x_std.unsqueeze(0)
    skew = x_norm.pow(3).mean(dim=0).clamp(-5.0, 5.0) / 5.0
    pos_frac = (x > 0).float().mean(dim=0)

    # Feature-target correlation stats [F, C]
    corr = (x_norm.T @ y_norm) / max(n_sup, 1)  # [F, C]
    corr = torch.nan_to_num(corr, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
    abs_corr = corr.abs()

    corr_mean = corr.mean(dim=-1)
    abs_corr_mean = abs_corr.mean(dim=-1)
    abs_corr_max = abs_corr.max(dim=-1).values
    # Nonlinear quadratic correlation |corr(x^2, y)|
    x2_c = x_norm.pow(2)
    x2_c = x2_c - x2_c.mean(dim=0, keepdim=True)
    x2_std = x2_c.pow(2).mean(dim=0, keepdim=True).sqrt().clamp(min=1e-6)
    corr_sq = ((x2_c / x2_std).T @ y_norm) / max(n_sup, 1)
    corr_sq_max = torch.nan_to_num(corr_sq, nan=0.0).abs().max(dim=-1).values.clamp(0.0, 1.0)

    base_stats = torch.stack(
        [
            x_mean.clamp(-10.0, 10.0) / 5.0,
            x_std.clamp(0.0, 10.0) / 5.0,
            x_min.clamp(-10.0, 10.0) / 5.0,
            x_max.clamp(-10.0, 10.0) / 5.0,
            q25.clamp(-10.0, 10.0) / 5.0,
            q50.clamp(-10.0, 10.0) / 5.0,
            q75.clamp(-10.0, 10.0) / 5.0,
            skew,
            pos_frac,
            corr_mean,
            abs_corr_mean,
            abs_corr_max,
            corr_sq_max,
            torch.full((f_dim,), math.log1p(f_dim) / 5.0, device=x.device),
            torch.full((f_dim,), math.log1p(n_sup) / 8.0, device=x.device),
            torch.full((f_dim,), math.log1p(c_dim) / 3.0, device=x.device),
        ],
        dim=-1,
    )  # [F, 16]
    feat_stats = torch.cat([base_stats, bin_profile], dim=-1)  # [F, 24]

    # Global Y stats [16]
    y_flat = y.reshape(-1)
    y_g_mean = y_flat.mean().clamp(-10.0, 10.0) / 5.0
    y_g_std = y_flat.std(unbiased=False).clamp(0.0, 10.0) / 5.0
    y_g_min = y_flat.min().clamp(-10.0, 10.0) / 5.0
    y_g_max = y_flat.max().clamp(-10.0, 10.0) / 5.0
    ac_mean = abs_corr_mean.mean()
    ac_max = abs_corr_max.max()
    ac_std = abs_corr_mean.std(unbiased=False) if f_dim > 1 else torch.zeros((), device=x.device)
    sq_max = corr_sq_max.max()
    sq_mean = corr_sq_max.mean()
    y_pos = (y_flat > 0.5).float().mean()
    y_zero = (y_flat.abs() < 1e-3).float().mean()

    global_stats = torch.stack(
        [
            y_g_mean.new_full((), math.log1p(n_sup) / 8.0),
            y_g_mean.new_full((), math.log1p(f_dim) / 5.0),
            y_g_mean.new_full((), math.log1p(c_dim) / 3.0),
            y_g_mean.new_full((), float(f_dim) / 64.0),
            y_g_mean.new_full((), float(c_dim) / 10.0),
            y_g_mean,
            y_g_std,
            y_g_min,
            y_g_max,
            ac_mean,
            ac_max,
            ac_std,
            sq_mean,
            sq_max,
            y_pos,
            y_zero,
        ]
    )  # [16]

    feat_stats = torch.nan_to_num(feat_stats, nan=0.0, posinf=2.0, neginf=-2.0)
    global_stats = torch.nan_to_num(global_stats, nan=0.0, posinf=2.0, neginf=-2.0)
    return feat_stats, global_stats


def _compute_shortest_path_buckets(
    num_nodes: int,
    edge_index_fwd: torch.Tensor,
    max_dist: int = 7,
) -> torch.Tensor:
    """Compute pairwise undirected/directed shortest-path distance matrix [N, N].

    Returns int64 matrix with values:
      0 = self
      1..max_dist = directed forward distance
      max_dist+1 .. 2*max_dist = directed reverse distance (no fwd path)
      2*max_dist+1 = unreachable
    """
    adj_fwd: list[list[int]] = [[] for _ in range(num_nodes)]
    adj_rev: list[list[int]] = [[] for _ in range(num_nodes)]
    src_list = edge_index_fwd[0].tolist()
    dst_list = edge_index_fwd[1].tolist()
    for s, d in zip(src_list, dst_list):
        adj_fwd[s].append(d)
        adj_rev[d].append(s)

    unreach = 2 * max_dist + 1
    dist_mat = [[unreach] * num_nodes for _ in range(num_nodes)]
    for i in range(num_nodes):
        dist_mat[i][i] = 0
        # BFS forward
        q: deque[tuple[int, int]] = deque([(i, 0)])
        seen = {i}
        while q:
            u, d = q.popleft()
            if d >= max_dist:
                continue
            for v in adj_fwd[u]:
                if v not in seen:
                    seen.add(v)
                    nd = d + 1
                    dist_mat[i][v] = nd
                    q.append((v, nd))
        # BFS reverse (only fill where no shorter forward path exists)
        q = deque([(i, 0)])
        seen_r = {i}
        while q:
            u, d = q.popleft()
            if d >= max_dist:
                continue
            for v in adj_rev[u]:
                if v not in seen_r:
                    seen_r.add(v)
                    nd = d + 1
                    if dist_mat[i][v] == unreach:
                        dist_mat[i][v] = max_dist + nd
                    q.append((v, nd))

    return torch.tensor(dist_mat, dtype=torch.long, device=edge_index_fwd.device)


def format_target_tensor(
    y: torch.Tensor,
    target_type: str,
    num_classes: int = 1,
) -> torch.Tensor:
    """Convert regression / binary / multiclass targets to float [B, C]."""
    if target_type == "multiclass":
        c = num_classes if num_classes >= 2 else (int(y.max().item()) + 1 if y.numel() > 0 else 1)
        return F.one_hot(y.long(), num_classes=c).float()
    if y.ndim == 1:
        return y.float().unsqueeze(-1)
    return y.float()


class TaskContextEncoder(nn.Module):
    """DeepSets / Set-Attention encoder for tabular support sets of arbitrary (F, C)."""

    def __init__(self, d_model: int = 256, n_heads: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = d_model
        # Feature token encoder from 16 distributional/corr stats + 8-bin E[Y|X_j] profile
        self.feat_proj = nn.Sequential(
            nn.Linear(24, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        # Task-type embedding: regression(0), binary(1), multiclass(2)
        self.task_type_emb = nn.Embedding(3, d_model)
        self.register_buffer("_tt_ids", torch.arange(3, dtype=torch.long), persistent=False)
        self.global_proj = nn.Sequential(
            nn.Linear(16, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        # Set-Attention block across feature tokens so features compare importance
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.feat_set_attn = nn.TransformerEncoder(
            enc_layer, num_layers=2, enable_nested_tensor=False
        )
        self.attn_pool_q = nn.Linear(d_model, 1)

        # Combine attention-pooled, mean-pooled, max-pooled feature summary + global stats
        self.fuse = nn.Sequential(
            nn.Linear(d_model * 4, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(
        self,
        x_support: torch.Tensor,
        y_support: torch.Tensor,
        target_type: str = "regression",
        num_classes: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (z_task [d_model], feat_tokens [F, d_model])."""
        y_float = format_target_tensor(y_support, target_type, num_classes=num_classes)
        feat_stats, global_stats = _safe_pearson_abs_stats(x_support, y_float)
        dtype = next(self.parameters()).dtype
        device = next(self.parameters()).device
        feat_stats = feat_stats.to(device=device, dtype=dtype)
        global_stats = global_stats.to(device=device, dtype=dtype)

        tt_id = {"regression": 0, "binary": 1, "multiclass": 2}.get(target_type, 0)
        tt_vec = self.task_type_emb(self._tt_ids[tt_id])

        h_feat = self.feat_proj(feat_stats) + tt_vec.unsqueeze(0)  # [F, D]
        h_feat = self.feat_set_attn(h_feat.unsqueeze(0)).squeeze(0)  # [F, D]

        # Multi-pooling over feature tokens (permutation-invariant)
        attn_w = F.softmax(self.attn_pool_q(h_feat).squeeze(-1), dim=0)
        pool_attn = (attn_w.unsqueeze(-1) * h_feat).sum(dim=0)
        pool_mean = h_feat.mean(dim=0)
        pool_max = h_feat.max(dim=0).values
        g_vec = self.global_proj(global_stats) + tt_vec

        z_task = self.fuse(torch.cat([pool_attn, pool_mean, pool_max, g_vec], dim=-1))
        return z_task, h_feat


class _BidirectionalGraphormerLayer(nn.Module):
    """Single Graphormer attention + explicit forward/reverse edge MP + SwiGLU FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        num_dist_buckets: int,
        ffn_mult: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # Pre-LN Graphormer attention with learnable structural distance bias
        self.norm_attn = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dist_bias = nn.Embedding(num_dist_buckets, n_heads)

        # Pre-LN explicit bidirectional message passing
        self.norm_mp = nn.LayerNorm(d_model)
        self.mp_fwd = nn.Linear(d_model, d_model)
        self.mp_rev = nn.Linear(d_model, d_model)
        self.mp_self = nn.Linear(d_model, d_model)
        self.mp_gate = nn.Linear(d_model * 2, d_model)

        # Pre-LN SwiGLU FFN
        ffn_dim = d_model * ffn_mult
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn_gate = nn.Linear(d_model, ffn_dim)
        self.ffn_up = nn.Linear(d_model, ffn_dim)
        self.ffn_down = nn.Linear(ffn_dim, d_model)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(
        self,
        h: torch.Tensor,
        edge_index_fwd: torch.Tensor,
        edge_index_rev: torch.Tensor,
        dist_mat: torch.Tensor,
    ) -> torch.Tensor:
        n_nodes = h.shape[0]

        # 1. Graphormer global self-attention with shortest-path structural bias
        hn = self.norm_attn(h)
        qkv = self.qkv(hn).view(n_nodes, 3, self.n_heads, self.head_dim)
        q = qkv[:, 0].transpose(0, 1)  # [H, N, Dh]
        k = qkv[:, 1].transpose(0, 1)
        v = qkv[:, 2].transpose(0, 1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        bias = self.dist_bias(dist_mat).permute(2, 0, 1)  # [H, N, N]
        attn = F.softmax(scores + bias, dim=-1)
        attn_out = torch.matmul(attn, v).transpose(0, 1).contiguous().view(n_nodes, self.d_model)
        h = h + self.drop(self.out_proj(attn_out))

        # 2. Explicit bidirectional edge message passing (autocast-safe dtype)
        hm = self.norm_mp(h)
        mp_self_out = self.mp_self(hm)
        msg_dtype = mp_self_out.dtype
        agg_fwd = hm.new_zeros(hm.shape, dtype=msg_dtype)
        agg_rev = hm.new_zeros(hm.shape, dtype=msg_dtype)
        if edge_index_fwd.shape[1] > 0:
            src_f, dst_f = edge_index_fwd[0], edge_index_fwd[1]
            m_f = self.mp_fwd(hm[src_f]).to(dtype=msg_dtype)
            agg_fwd.index_add_(0, dst_f, m_f)
            deg_f = hm.new_zeros(n_nodes, dtype=msg_dtype)
            deg_f.index_add_(0, dst_f, torch.ones_like(dst_f, dtype=msg_dtype))
            agg_fwd = agg_fwd / deg_f.clamp(min=1.0).unsqueeze(-1)

        if edge_index_rev.shape[1] > 0:
            src_r, dst_r = edge_index_rev[0], edge_index_rev[1]
            m_r = self.mp_rev(hm[src_r]).to(dtype=msg_dtype)
            agg_rev.index_add_(0, dst_r, m_r)
            deg_r = hm.new_zeros(n_nodes, dtype=msg_dtype)
            deg_r.index_add_(0, dst_r, torch.ones_like(dst_r, dtype=msg_dtype))
            agg_rev = agg_rev / deg_r.clamp(min=1.0).unsqueeze(-1)

        msg = mp_self_out + agg_fwd + agg_rev
        gate = torch.sigmoid(self.mp_gate(torch.cat([hm.to(msg_dtype), msg], dim=-1)))
        h = h + self.drop((gate * msg).to(h.dtype))

        # 3. SwiGLU FFN
        hf = self.norm_ffn(h)
        ffn_out = self.ffn_down(F.silu(self.ffn_gate(hf)) * self.ffn_up(hf))
        h = h + self.drop(ffn_out)
        return h


class GraphEncoder(nn.Module):
    """4-layer bidirectional Graphormer + Task Context Encoder."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        num_layers: int = 4,
        max_dist: int = 7,
        ffn_mult: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_dist = max_dist
        num_ops = max(OP_TYPE_TO_ID.values()) + 2
        num_dist_buckets = 2 * max_dist + 2

        self.task_encoder = TaskContextEncoder(d_model=d_model, n_heads=4, dropout=dropout)

        # Node feature embeddings for [op_type_id, in_dim, out_dim, activation_id, is_residual, depth_pos]
        self.op_emb = nn.Embedding(num_ops, d_model)
        self.act_emb = nn.Embedding(8, d_model)
        self.res_emb = nn.Embedding(2, d_model)
        self.cont_proj = nn.Linear(3, d_model)
        self.in_norm = nn.LayerNorm(d_model)

        # FiLM task injection into all DAG nodes
        self.task_film = nn.Linear(d_model, d_model * 2)

        self.layers = nn.ModuleList(
            [
                _BidirectionalGraphormerLayer(
                    d_model=d_model,
                    n_heads=n_heads,
                    num_dist_buckets=num_dist_buckets,
                    ffn_mult=ffn_mult,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self._dist_cache: dict[
            tuple[int, int, int, torch.device],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}

    def encode_node_inputs(self, node_features: torch.Tensor) -> torch.Tensor:
        """Embed raw DAG node features [N, 6] into [N, d_model]."""
        op_id = node_features[:, 0].long().clamp(0, self.op_emb.num_embeddings - 1)
        in_d = torch.log1p(node_features[:, 1].clamp(min=0.0)) / 5.0
        out_d = torch.log1p(node_features[:, 2].clamp(min=0.0)) / 5.0
        act_id = node_features[:, 3].long().clamp(0, self.act_emb.num_embeddings - 1)
        is_res = node_features[:, 4].long().clamp(0, 1)
        depth_pos = node_features[:, 5]

        cont = torch.stack([in_d, out_d, depth_pos], dim=-1).to(dtype=self.cont_proj.weight.dtype)
        h = self.op_emb(op_id) + self.act_emb(act_id) + self.res_emb(is_res) + self.cont_proj(cont)
        return self.in_norm(h)

    def forward(
        self,
        dag: DAGGraph,
        x_support: torch.Tensor,
        y_support: torch.Tensor,
        target_type: str = "regression",
        num_classes: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode DAG + support dataset into node embeddings, task embedding, and feature tokens.

        Returns:
            (h_nodes [N, d_model], z_task [d_model], feat_tokens [F, d_model])
        """
        device = next(self.parameters()).device
        dist_key = (dag.dag_id, dag.num_nodes, dag.num_edges, device)
        cached_dag = self._dist_cache.get(dist_key)
        if cached_dag is None:
            node_features = dag.node_features.to(device)
            edge_fwd = dag.edge_index_fwd.to(device)
            edge_rev = dag.edge_index_rev.to(device)
            dist_mat = _compute_shortest_path_buckets(
                dag.num_nodes, edge_fwd, max_dist=self.max_dist
            )
            if len(self._dist_cache) > 2048:
                self._dist_cache.clear()
            self._dist_cache[dist_key] = (node_features, edge_fwd, edge_rev, dist_mat)
        else:
            node_features, edge_fwd, edge_rev, dist_mat = cached_dag

        z_task, feat_tokens = self.task_encoder(
            x_support, y_support, target_type=target_type, num_classes=num_classes
        )
        h = self.encode_node_inputs(node_features)

        # Inject global task context via residual + FiLM modulation
        gamma, beta = self.task_film(z_task).chunk(2, dim=-1)
        h = h * (1.0 + 0.1 * torch.tanh(gamma).unsqueeze(0)) + beta.unsqueeze(0)

        for layer in self.layers:
            h = layer(h, edge_fwd, edge_rev, dist_mat)

        return self.out_norm(h), z_task, feat_tokens
