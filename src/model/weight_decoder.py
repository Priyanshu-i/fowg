"""Shape-agnostic chunked + low-rank weight decoder with variance-preserving scaling.

Decodes arbitrary child parameter shapes from contextualized DAG node embeddings:
- 2D weights ``(out_dim, in_dim)``:
    Low-rank factor product ``(U @ V^T) / sqrt(rank)`` + tiled chunk residual blocks
    (chunk size 16x16), sliced cleanly to exact ``(out_dim, in_dim)``.
    For input-layer Linear weights, optional per-feature token modulation allows
    explicit down-weighting of dummy noise columns.
- 1D parameters ``(dim,)``:
    Dedicated lightweight 1D chunk decoder with semantic centering:
      - ``LayerNorm.weight`` / ``RMSNorm.weight`` centered at ``1.0`` (for W_0)
      - ``bias`` centered at ``0.0``
- Variance-preserving hypernetwork scaling:
    Scales 2D weights by ``gain / sqrt(in_dim)`` so activations stay near unit
    variance across depths 2 to 8 without exploding or collapsing.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.arch.fx_graph import DAGGraph


def _make_2d_chunk_coords(
    n_rows: int,
    n_cols: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build smooth 16-dim sinusoidal positional encoding for (n_rows, n_cols) chunk grid."""
    r = torch.linspace(0.0, 1.0, n_rows, device=device, dtype=torch.float32)
    c = torch.linspace(0.0, 1.0, n_cols, device=device, dtype=torch.float32)
    rr, cc = torch.meshgrid(r, c, indexing="ij")
    rr = rr.reshape(-1, 1)
    cc = cc.reshape(-1, 1)
    freqs = torch.tensor([1.0, 2.0, 4.0, 8.0], device=device, dtype=torch.float32) * math.pi
    enc = torch.cat(
        [
            torch.sin(rr * freqs),
            torch.cos(rr * freqs),
            torch.sin(cc * freqs),
            torch.cos(cc * freqs),
        ],
        dim=-1,
    )
    return enc.to(dtype=dtype)


def _make_1d_chunk_coords(
    n_chunks: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    pos = torch.linspace(0.0, 1.0, n_chunks, device=device, dtype=torch.float32).unsqueeze(-1)
    freqs = torch.tensor([1.0, 2.0, 4.0, 8.0], device=device, dtype=torch.float32) * math.pi
    return torch.cat([torch.sin(pos * freqs), torch.cos(pos * freqs)], dim=-1).to(dtype=dtype)


class _CoordCache:
    """Tiny device-aware cache for chunk sinusoidal coordinate grids."""

    def __init__(self) -> None:
        self._c2d: dict[tuple[int, int, torch.device, torch.dtype], torch.Tensor] = {}
        self._c1d: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}

    def get_2d(
        self, n_rows: int, n_cols: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        key = (n_rows, n_cols, device, dtype)
        t = self._c2d.get(key)
        if t is None:
            t = _make_2d_chunk_coords(n_rows, n_cols, device, dtype)
            self._c2d[key] = t
        return t

    def get_1d(self, n_chunks: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (n_chunks, device, dtype)
        t = self._c1d.get(key)
        if t is None:
            t = _make_1d_chunk_coords(n_chunks, device, dtype)
            self._c1d[key] = t
        return t


class ShapeAgnosticWeightDecoder(nn.Module):
    """Decodes full parameter dicts ``W_0`` or updates ``Delta W_t`` of arbitrary shapes."""

    def __init__(
        self,
        d_model: int = 256,
        max_dim: int = 128,
        rank: int = 32,
        chunk_size: int = 16,
        hidden_dim: int = 512,
        is_delta: bool = False,
        gain_2d: float = 1.25,
        chunk_mix: float = 0.35,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_dim = max_dim
        self.rank = rank
        self.chunk_size = chunk_size
        self.is_delta = is_delta
        self.gain_2d = gain_2d
        self.chunk_mix = chunk_mix

        # Shape + role conditioning: [log_in, log_out, in/128, out/128, is_norm_w, is_bias]
        self.shape_proj = nn.Linear(6, d_model)
        self.ctx_norm = nn.LayerNorm(d_model)

        # Low-rank factor heads: U [max_dim, rank], V [max_dim, rank]
        self.u_head = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, max_dim * rank),
        )
        self.v_head = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, max_dim * rank),
        )

        # Chunked residual head for full-rank expressivity beyond rank `rank`
        self.chunk_2d_head = nn.Sequential(
            nn.Linear(d_model + 16, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, chunk_size * chunk_size),
        )

        # Optional per-feature input column modulation for first Linear layer
        self.feat_col_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )

        # Learnable log-scale adjustment for 2D weights (initialized at 0 -> factor 1.0)
        self.log_scale_2d = nn.Linear(d_model, 1)

        # Dedicated lightweight 1D chunk decoder (biases, LayerNorm/RMSNorm scales)
        self.chunk_1d_head = nn.Sequential(
            nn.Linear(d_model + 8, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, chunk_size),
        )
        self.log_scale_1d = nn.Linear(d_model, 1)
        self._coord_cache = _CoordCache()
        self._plan_cache: dict[tuple[int, int, torch.device, torch.dtype], dict[str, object]] = {}

        self._init_variance_preserving()

    def _init_variance_preserving(self) -> None:
        """Initialize decoder heads so decoded W_0 activations remain unit-variance."""
        for head in (self.u_head, self.v_head):
            nn.init.kaiming_uniform_(head[0].weight, a=math.sqrt(5))
            nn.init.zeros_(head[0].bias)
            # Final linear layer outputs unit-std factors U, V given unit-ish hidden state
            nn.init.normal_(head[2].weight, mean=0.0, std=1.0 / math.sqrt(head[2].in_features))
            nn.init.zeros_(head[2].bias)

        nn.init.normal_(
            self.chunk_2d_head[2].weight,
            mean=0.0,
            std=1.0 / math.sqrt(self.chunk_2d_head[2].in_features),
        )
        nn.init.zeros_(self.chunk_2d_head[2].bias)

        nn.init.zeros_(self.log_scale_2d.weight)
        nn.init.zeros_(self.log_scale_2d.bias)
        nn.init.zeros_(self.log_scale_1d.weight)
        nn.init.zeros_(self.log_scale_1d.bias)

        nn.init.normal_(
            self.chunk_1d_head[2].weight,
            mean=0.0,
            std=0.05 / math.sqrt(self.chunk_1d_head[2].in_features),
        )
        nn.init.zeros_(self.chunk_1d_head[2].bias)

        nn.init.zeros_(self.feat_col_gate[2].weight)
        nn.init.zeros_(self.feat_col_gate[2].bias)

    def _shape_ctx(
        self,
        h_node: torch.Tensor,
        out_dim: int,
        in_dim: int,
        is_norm_weight: bool,
        is_bias: bool,
    ) -> torch.Tensor:
        s_vec = torch.tensor(
            [
                math.log1p(in_dim) / 5.0,
                math.log1p(out_dim) / 5.0,
                float(in_dim) / float(self.max_dim),
                float(out_dim) / float(self.max_dim),
                1.0 if is_norm_weight else 0.0,
                1.0 if is_bias else 0.0,
            ],
            device=h_node.device,
            dtype=self.shape_proj.weight.dtype,
        )
        return self.ctx_norm(h_node + self.shape_proj(s_vec))

    def _decode_2d(
        self,
        h_node: torch.Tensor,
        out_dim: int,
        in_dim: int,
        feat_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ctx = self._shape_ctx(h_node, out_dim, in_dim, is_norm_weight=False, is_bias=False)

        # Low-rank branch supporting arbitrary dimensions via tiling if > max_dim
        u_raw = self.u_head(ctx).view(self.max_dim, self.rank)
        v_raw = self.v_head(ctx).view(self.max_dim, self.rank)
        if out_dim <= self.max_dim:
            u = u_raw[:out_dim]
        else:
            reps = math.ceil(out_dim / self.max_dim)
            u = u_raw.repeat(reps, 1)[:out_dim]
        if in_dim <= self.max_dim:
            v = v_raw[:in_dim]
        else:
            reps = math.ceil(in_dim / self.max_dim)
            v = v_raw.repeat(reps, 1)[:in_dim]

        # Normalize factor RMS to keep (U @ V^T) / sqrt(rank) near unit variance
        u_rms = u.float().pow(2).mean().sqrt().clamp(min=1e-4).to(u.dtype)
        v_rms = v.float().pow(2).mean().sqrt().clamp(min=1e-4).to(v.dtype)
        w_lr = (u / u_rms) @ (v / v_rms).T / math.sqrt(self.rank)

        # Chunked residual branch [n_r * cs, n_c * cs] -> [:out_dim, :in_dim]
        cs = self.chunk_size
        n_r = math.ceil(out_dim / cs)
        n_c = math.ceil(in_dim / cs)
        coords = _make_2d_chunk_coords(n_r, n_c, ctx.device, ctx.dtype)
        ctx_rep = ctx.unsqueeze(0).expand(coords.shape[0], -1)
        chunks = self.chunk_2d_head(torch.cat([ctx_rep, coords], dim=-1))  # [nr*nc, cs*cs]
        w_chunk = (
            chunks.view(n_r, n_c, cs, cs)
            .permute(0, 2, 1, 3)
            .contiguous()
            .view(n_r * cs, n_c * cs)[:out_dim, :in_dim]
        )
        c_rms = w_chunk.float().pow(2).mean().sqrt().clamp(min=1e-4).to(w_chunk.dtype)
        w_chunk = w_chunk / c_rms

        # Variance-preserving blend + fan-in scaling
        norm_denom = math.sqrt(1.0 + self.chunk_mix * self.chunk_mix)
        w_raw = (w_lr + self.chunk_mix * w_chunk) / norm_denom

        log_s = self.log_scale_2d(ctx).squeeze(-1).clamp(-1.5, 1.5)
        fan_in_scale = (self.gain_2d / math.sqrt(max(in_dim, 1))) * torch.exp(log_s)
        w = w_raw * fan_in_scale

        # Optional per-feature input column gating for first Linear layer
        if feat_tokens is not None and feat_tokens.shape[0] == in_dim:
            h_exp = ctx.unsqueeze(0).expand(in_dim, -1)
            gate_logit = self.feat_col_gate(torch.cat([feat_tokens, h_exp], dim=-1)).squeeze(-1)
            if self.is_delta:
                col_scale = torch.tanh(gate_logit) + 1.0  # centered at 1.0 in [0, 2]
            else:
                col_scale = 2.0 * torch.sigmoid(gate_logit)  # centered at 1.0 in (0, 2)
            w = w * col_scale.unsqueeze(0)

        return w

    def _decode_1d(
        self,
        h_node: torch.Tensor,
        dim: int,
        is_norm_weight: bool,
        is_bias: bool,
    ) -> torch.Tensor:
        ctx = self._shape_ctx(
            h_node, out_dim=dim, in_dim=1, is_norm_weight=is_norm_weight, is_bias=is_bias
        )
        cs = self.chunk_size
        n_c = math.ceil(dim / cs)
        coords = _make_1d_chunk_coords(n_c, ctx.device, ctx.dtype)
        ctx_rep = ctx.unsqueeze(0).expand(n_c, -1)
        raw = self.chunk_1d_head(torch.cat([ctx_rep, coords], dim=-1)).reshape(-1)[:dim]
        log_s = self.log_scale_1d(ctx).squeeze(-1).clamp(-1.5, 1.5)
        delta = raw * torch.exp(log_s)

        if self.is_delta:
            return delta
        if is_norm_weight:
            # Norm weights MUST start centered around 1.0 to preserve activation variance
            return 1.0 + delta
        return delta

    def _get_decode_plan(
        self,
        dag: DAGGraph,
        param_shapes: dict[str, tuple[int, ...]],
        device: torch.device,
        dtype: torch.dtype,
    ) -> dict[str, object]:
        """Cache static shape/index/coordinate tensors per DAG to avoid H2D copies in K-step loop."""
        key = (dag.dag_id, len(param_shapes), device, dtype)
        cached = self._plan_cache.get(key)
        if cached is not None:
            return cached

        cs = self.chunk_size
        first_linear_node: int | None = None
        linear_nodes = [i for i, op in enumerate(dag.node_ops) if op == "linear"]
        if linear_nodes:
            first_linear_node = min(
                linear_nodes, key=lambda idx: float(dag.node_features[idx, 5].item())
            )

        items_2d: list[tuple[str, int, int, int]] = []
        items_1d: list[tuple[str, int, int, bool, bool]] = []
        for pname, shape in param_shapes.items():
            node_idx = dag.param_to_node[pname]
            if len(shape) == 2:
                items_2d.append((pname, node_idx, shape[0], shape[1]))
            elif len(shape) == 1:
                node_op = dag.node_ops[node_idx]
                is_nw = node_op in ("layernorm", "rmsnorm") and pname.endswith(".weight")
                is_b = pname.endswith(".bias")
                items_1d.append((pname, node_idx, shape[0], is_nw, is_b))
            else:
                raise ValueError(f"Unsupported parameter shape {shape} for {pname!r}")

        plan: dict[str, object] = {
            "first_linear_node": first_linear_node,
            "items_2d": items_2d,
            "items_1d": items_1d,
        }

        if items_2d:
            plan["node_idxs_2d"] = torch.tensor(
                [it[1] for it in items_2d], device=device, dtype=torch.long
            )
            plan["s_vecs_2d"] = torch.tensor(
                [
                    [
                        math.log1p(in_d) / 5.0,
                        math.log1p(out_d) / 5.0,
                        float(in_d) / float(self.max_dim),
                        float(out_d) / float(self.max_dim),
                        0.0,
                        0.0,
                    ]
                    for _, _, out_d, in_d in items_2d
                ],
                device=device,
                dtype=dtype,
            )
            plan["inv_sqrt_in"] = torch.tensor(
                [self.gain_2d / math.sqrt(max(in_d, 1)) for _, _, _, in_d in items_2d],
                device=device,
                dtype=dtype,
            )
            coords_2d_list = []
            ctx_gather_2d = []
            chunk_meta = []
            off = 0
            for idx_p, (_, _, out_d, in_d) in enumerate(items_2d):
                n_r = math.ceil(out_d / cs)
                n_c = math.ceil(in_d / cs)
                cnt = n_r * n_c
                coords_2d_list.append(self._coord_cache.get_2d(n_r, n_c, device, dtype))
                ctx_gather_2d.extend([idx_p] * cnt)
                chunk_meta.append((off, n_r, n_c, cnt))
                off += cnt
            plan["coords_2d"] = torch.cat(coords_2d_list, dim=0)
            plan["ctx_gather_2d"] = torch.tensor(ctx_gather_2d, device=device, dtype=torch.long)
            plan["chunk_meta"] = chunk_meta

        if items_1d:
            plan["node_idxs_1d"] = torch.tensor(
                [it[1] for it in items_1d], device=device, dtype=torch.long
            )
            plan["s_vecs_1d"] = torch.tensor(
                [
                    [
                        math.log1p(1) / 5.0,
                        math.log1p(dim) / 5.0,
                        1.0 / float(self.max_dim),
                        float(dim) / float(self.max_dim),
                        1.0 if is_nw else 0.0,
                        1.0 if is_b else 0.0,
                    ]
                    for _, _, dim, is_nw, is_b in items_1d
                ],
                device=device,
                dtype=dtype,
            )
            c1_list = []
            ctx_gather_1d = []
            c1_meta = []
            off1 = 0
            for idx_p, (_, _, dim, _, _) in enumerate(items_1d):
                n_c = math.ceil(dim / cs)
                c1_list.append(self._coord_cache.get_1d(n_c, device, dtype))
                ctx_gather_1d.extend([idx_p] * n_c)
                c1_meta.append((off1, n_c))
                off1 += n_c
            plan["coords_1d"] = torch.cat(c1_list, dim=0)
            plan["ctx_gather_1d"] = torch.tensor(ctx_gather_1d, device=device, dtype=torch.long)
            plan["c1_meta"] = c1_meta

        if len(self._plan_cache) > 2048:
            self._plan_cache.clear()
        self._plan_cache[key] = plan
        return plan

    def decode_params(
        self,
        h_nodes: torch.Tensor,
        dag: DAGGraph,
        param_shapes: dict[str, tuple[int, ...]],
        feat_tokens: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Batched, cached, zero-sync decoding of a complete parameter dict."""
        device = h_nodes.device
        dtype = h_nodes.dtype
        plan = self._get_decode_plan(dag, param_shapes, device, dtype)

        decoded: dict[str, torch.Tensor] = {}
        cs = self.chunk_size
        norm_denom = math.sqrt(1.0 + self.chunk_mix * self.chunk_mix)
        inv_sqrt_rank = 1.0 / math.sqrt(self.rank)
        first_linear_node = plan["first_linear_node"]

        # ---- Batched 2D decode (single U/V/chunk matmul + single bmm!) ----
        items_2d: list[tuple[str, int, int, int]] = plan["items_2d"]  # type: ignore[assignment]
        if items_2d:
            n2 = len(items_2d)
            node_idxs_2d: torch.Tensor = plan["node_idxs_2d"]  # type: ignore[assignment]
            s_vecs_2d: torch.Tensor = plan["s_vecs_2d"]  # type: ignore[assignment]
            ctx_2d = self.ctx_norm(h_nodes[node_idxs_2d] + self.shape_proj(s_vecs_2d))

            u_all = self.u_head(ctx_2d).view(n2, self.max_dim, self.rank)
            v_all = self.v_head(ctx_2d).view(n2, self.max_dim, self.rank)
            log_s_all = self.log_scale_2d(ctx_2d).squeeze(-1).clamp(-1.5, 1.5)

            # Single batched low-rank RMS normalization + bmm across all 2D matrices
            u_rms = u_all.pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp(min=1e-4)
            v_rms = v_all.pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp(min=1e-4)
            w_lr_all = torch.bmm(u_all / u_rms, (v_all / v_rms).transpose(1, 2)) * inv_sqrt_rank

            # Single batched chunk head forward across all chunks of all 2D matrices
            ctx_gather_2d: torch.Tensor = plan["ctx_gather_2d"]  # type: ignore[assignment]
            coords_2d: torch.Tensor = plan["coords_2d"]  # type: ignore[assignment]
            chunks_all = self.chunk_2d_head(
                torch.cat([ctx_2d[ctx_gather_2d], coords_2d.to(dtype=ctx_2d.dtype)], dim=-1)
            )
            inv_sqrt_in: torch.Tensor = plan["inv_sqrt_in"]  # type: ignore[assignment]
            scales_2d = inv_sqrt_in.to(dtype=log_s_all.dtype) * torch.exp(log_s_all)
            chunk_meta: list[tuple[int, int, int, int]] = plan["chunk_meta"]  # type: ignore[assignment]

            # Normalize all chunk grids in one op
            c_rms_all = chunks_all.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-4)
            chunks_norm = chunks_all / c_rms_all

            for idx_p, (pname, node_idx, out_d, in_d) in enumerate(items_2d):
                if out_d <= self.max_dim and in_d <= self.max_dim:
                    w_lr = w_lr_all[idx_p, :out_d, :in_d]
                else:
                    u = u_all[idx_p] / u_rms[idx_p]
                    v = v_all[idx_p] / v_rms[idx_p]
                    if out_d > self.max_dim:
                        u = u.repeat(math.ceil(out_d / self.max_dim), 1)[:out_d]
                    else:
                        u = u[:out_d]
                    if in_d > self.max_dim:
                        v = v.repeat(math.ceil(in_d / self.max_dim), 1)[:in_d]
                    else:
                        v = v[:in_d]
                    w_lr = (u @ v.T) * inv_sqrt_rank

                c_off, n_r, n_c, cnt = chunk_meta[idx_p]
                w_chunk = (
                    chunks_norm[c_off : c_off + cnt]
                    .view(n_r, n_c, cs, cs)
                    .permute(0, 2, 1, 3)
                    .contiguous()
                    .view(n_r * cs, n_c * cs)[:out_d, :in_d]
                )
                w = ((w_lr + self.chunk_mix * w_chunk) / norm_denom) * scales_2d[idx_p]

                if (
                    feat_tokens is not None
                    and first_linear_node is not None
                    and node_idx == first_linear_node
                    and feat_tokens.shape[0] == in_d
                ):
                    h_exp = ctx_2d[idx_p].unsqueeze(0).expand(in_d, -1)
                    ft_d = feat_tokens.to(dtype=h_exp.dtype)
                    gate_logit = self.feat_col_gate(torch.cat([ft_d, h_exp], dim=-1)).squeeze(-1)
                    col_scale = (
                        torch.tanh(gate_logit) + 1.0
                        if self.is_delta
                        else 2.0 * torch.sigmoid(gate_logit)
                    )
                    w = w * col_scale.unsqueeze(0)

                decoded[pname] = w

        # ---- Batched 1D decode ----
        items_1d: list[tuple[str, int, int, bool, bool]] = plan["items_1d"]  # type: ignore[assignment]
        if items_1d:
            node_idxs_1d: torch.Tensor = plan["node_idxs_1d"]  # type: ignore[assignment]
            s_vecs_1d: torch.Tensor = plan["s_vecs_1d"]  # type: ignore[assignment]
            ctx_1d = self.ctx_norm(h_nodes[node_idxs_1d] + self.shape_proj(s_vecs_1d))
            scales_1d = torch.exp(self.log_scale_1d(ctx_1d).squeeze(-1).clamp(-1.5, 1.5))

            ctx_gather_1d: torch.Tensor = plan["ctx_gather_1d"]  # type: ignore[assignment]
            coords_1d: torch.Tensor = plan["coords_1d"]  # type: ignore[assignment]
            raw_1d_all = self.chunk_1d_head(
                torch.cat([ctx_1d[ctx_gather_1d], coords_1d.to(dtype=ctx_1d.dtype)], dim=-1)
            )
            c1_meta: list[tuple[int, int]] = plan["c1_meta"]  # type: ignore[assignment]
            for idx_p, (pname, _, dim, is_nw, _) in enumerate(items_1d):
                c_off, n_c = c1_meta[idx_p]
                delta = raw_1d_all[c_off : c_off + n_c].reshape(-1)[:dim] * scales_1d[idx_p]
                decoded[pname] = (1.0 + delta) if (not self.is_delta and is_nw) else delta

        return decoded
