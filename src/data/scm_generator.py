"""Fast procedural Structural Causal Model (SCM) task generator.

Generates synthetic tabular prediction tasks (regression, binary classification,
multiclass classification) entirely in RAM (< 1 ms on CPU) with:
- Multi-layer nonlinear causal DAG edges (polynomials, sine waves, thresholds,
  tanh saturation, rectified/abs transforms, and multiplicative interactions)
- Controlled Gaussian noise so the Bayes-optimal ceiling is known analytically
- Injected pure random dummy-noise columns for feature-immunity testing
- Leakage-free standardization fit strictly on the support split
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from src.config import SCMConfig

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_TWO_PI = 2.0 * math.pi
_F0 = np.float32(0.0)
_F03 = np.float32(0.3)
_F05 = np.float32(0.5)
_F06 = np.float32(0.6)
_F08 = np.float32(0.8)
_F1 = np.float32(1.0)
_FM1 = np.float32(-1.0)
_F12 = np.float32(1.2)
_F15 = np.float32(1.5)
_F16 = np.float32(1.6)
_F19 = np.float32(1.9)
_F2 = np.float32(2.0)
_F025 = np.float32(0.25)
_F_PI = np.float32(math.pi)
_F_TWO_PI = np.float32(_TWO_PI)


@dataclass
class SCMTask:
    """A single procedurally generated tabular meta-learning task."""

    x_support: torch.Tensor
    y_support: torch.Tensor
    x_query: torch.Tensor
    y_query: torch.Tensor
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_tuple(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Return standard 5-tuple (X_support, Y_support, X_query, Y_query, metadata)."""
        return self.x_support, self.y_support, self.x_query, self.y_query, self.metadata

    def to(self, device: torch.device | str) -> "SCMTask":
        """Move task tensors to the requested device."""
        return SCMTask(
            x_support=self.x_support.to(device),
            y_support=self.y_support.to(device),
            x_query=self.x_query.to(device),
            y_query=self.y_query.to(device),
            metadata=self.metadata,
        )


def _safe_standardize_1d(arr: np.ndarray, clip: float = 10.0) -> tuple[np.ndarray, float, float]:
    """Fast 1D standardization with minimal overhead."""
    n = arr.shape[0]
    mean = float(arr.sum()) / n
    out = arr - mean
    var = float(np.dot(out, out)) / n
    if not math.isfinite(var) or var < 1e-12:
        std = 1.0
    else:
        std = math.sqrt(var)
        out *= 1.0 / std
    np.maximum(out, -clip, out=out)
    np.minimum(out, clip, out=out)
    return out, mean, std


def _erf_approx_vec(z: np.ndarray) -> np.ndarray:
    """Fast vectorized standard normal CDF approximation (max error < 1.5e-7)."""
    x = z * _INV_SQRT2
    sign = np.sign(x)
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = t * (
        0.254829592
        + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))
    )
    erf = sign * (1.0 - poly * np.exp(-ax * ax))
    return 0.5 * (1.0 + erf)


def _apply_bucketed_mechanisms(
    parent_vals: np.ndarray,
    counts: list[int],
    np_rng: np.random.Generator,
    clip: float,
) -> np.ndarray:
    """Apply 5 nonlinear mechanisms on contiguous op-grouped slices (zero masks/scatters)."""
    m, n = parent_vals.shape
    out = np.empty((m, n), dtype=np.float32)
    off = 0

    k0 = counts[0]
    if k0:
        x = parent_vals[off : off + k0]
        u = np_rng.random((3, k0, 1), dtype=np.float32)
        out[off : off + k0] = x * (
            (u[0] * _F2 - _F1) + x * ((u[1] * _F12 - _F06) + x * (u[2] * _F05 - _F025))
        )
        off += k0

    k1 = counts[1]
    if k1:
        x = parent_vals[off : off + k1]
        u = np_rng.random((2, k1, 1), dtype=np.float32)
        out[off : off + k1] = np.sin(x * (_F06 + u[0] * _F19) + (u[1] * _F_TWO_PI - _F_PI))
        off += k1

    k2 = counts[2]
    if k2:
        x = parent_vals[off : off + k2]
        u = np_rng.random((3, k2, 1), dtype=np.float32)
        signs = np.where(u[2] < _F05, _FM1, _F1)
        out[off : off + k2] = (x > (u[0] * _F2 - _F1)) * ((_F05 + u[1] * _F15) * signs)
        off += k2

    k3 = counts[3]
    if k3:
        x = parent_vals[off : off + k3]
        u = np_rng.random((2, k3, 1), dtype=np.float32)
        out[off : off + k3] = np.tanh(x * (_F05 + u[0] * _F2) + (u[1] * _F16 - _F08))
        off += k3

    k4 = counts[4]
    if k4:
        x = parent_vals[off : off + k4]
        shift = np_rng.random((k4, 1), dtype=np.float32) - _F05
        out[off : off + k4] = np.maximum(_F0, x - shift) - _F03 * np.abs(x)

    np.maximum(out, -clip, out=out)
    np.minimum(out, clip, out=out)
    return out


def _sample_distinct_fast(n: int, k: int, rand: Any) -> list[int]:
    if k == 1:
        return [int(rand() * n)]
    if k >= n:
        return list(range(n))
    picked: list[int] = []
    while len(picked) < k:
        v = int(rand() * n)
        if v not in picked:
            picked.append(v)
    return picked


def _combine_subset_batched(
    nodes: np.ndarray,
    parents: list[int],
    py_rng: random.Random,
    np_rng: np.random.Generator,
    clip: float,
) -> np.ndarray:
    """Compute a nonlinear + interactive combination of a parent index list."""
    k = len(parents)
    rand = py_rng.random
    buckets: list[list[int]] = [[], [], [], [], []]
    for p in parents:
        buckets[int(rand() * 5.0)].append(p)
    ordered = buckets[0] + buckets[1] + buckets[2] + buckets[3] + buckets[4]
    counts = [len(b) for b in buckets]

    p_vals = nodes[ordered]
    transformed = _apply_bucketed_mechanisms(p_vals, counts, np_rng, clip)
    uw = np_rng.random((2, k), dtype=np.float32)
    weights = (np.float32(0.4) + uw[0]) * np.where(uw[1] < _F05, _FM1, _F1)
    acc = weights @ transformed  # [N]

    if k >= 2 and rand() < 0.75:
        i = int(rand() * k)
        j = int(rand() * (k - 1))
        if j >= i:
            j += 1
        iw = np.float32((0.3 + rand() * 0.9) * (1.0 if rand() < 0.5 else -1.0))
        acc += iw * (p_vals[i] * p_vals[j])

    np.maximum(acc, -clip, out=acc)
    np.minimum(acc, clip, out=acc)
    return acc


class SCMTaskGenerator:
    """On-the-fly procedural Structural Causal Model (SCM) task generator."""

    def __init__(self, config: SCMConfig | None = None, seed: int = 42) -> None:
        self.config = config or SCMConfig()
        self.base_seed = seed
        self._np_rng = np.random.default_rng(seed)
        self._py_rng = random.Random(seed)

    def sample_task(
        self,
        *,
        seed: int | None = None,
        target_type: str | None = None,
        num_causal: int | None = None,
        num_dummy: int | None = None,
        n_support: int | None = None,
        n_query: int | None = None,
        noise_std: float | None = None,
    ) -> SCMTask:
        """Sample a single SCM task in < 2 ms on CPU."""
        t0 = time.perf_counter()
        cfg = self.config
        if seed is None:
            py_rng = self._py_rng
            np_rng = self._np_rng
            task_seed = int(py_rng.random() * (2**31 - 1))
        else:
            task_seed = int(seed)
            py_rng = random.Random(task_seed)
            np_rng = np.random.default_rng(task_seed)

        rand = py_rng.random
        n_causal = (
            int(num_causal)
            if num_causal is not None
            else cfg.min_causal_features
            + int(rand() * (cfg.max_causal_features - cfg.min_causal_features + 1))
        )
        n_dummy = (
            int(num_dummy)
            if num_dummy is not None
            else cfg.min_dummy_features
            + int(rand() * (cfg.max_dummy_features - cfg.min_dummy_features + 1))
        )
        n_sup = int(n_support) if n_support is not None else cfg.n_support
        n_qry = int(n_query) if n_query is not None else cfg.n_query
        n_total = n_sup + n_qry
        total_features = n_causal + n_dummy
        clip = float(cfg.clip_value)

        if target_type is None:
            u = rand()
            cum = 0.0
            total_p = sum(cfg.target_type_probs)
            target_type = cfg.target_types[-1]
            for tt, tp in zip(cfg.target_types, cfg.target_type_probs):
                cum += tp / total_p
                if u <= cum:
                    target_type = tt
                    break

        if noise_std is None:
            eps_std = cfg.noise_std_min + rand() * (cfg.noise_std_max - cfg.noise_std_min)
        else:
            eps_std = float(noise_std)

        # Single Gaussian draw for all causal + dummy features [F, N]
        x_feat_major = np_rng.standard_normal((total_features, n_total), dtype=np.float32)
        nodes = x_feat_major[:n_causal]

        # Tiered acyclic causal DAG: tier 0 = roots, tiers 1..T = nonlinear causal layers
        n_roots = max(2, min(n_causal, max(2, n_causal // 3)))
        remaining = n_causal - n_roots
        n_tiers = 1 if remaining <= 3 else (2 if remaining <= 10 else 3)
        tier_sizes = [remaining // n_tiers + (1 if t < remaining % n_tiers else 0) for t in range(n_tiers)]

        # Style root distributions in one slice
        if n_roots > 0:
            root_kinds = np_rng.integers(0, 3, size=n_roots)
            u_mask = root_kinds == 1
            if u_mask.any():
                nodes[:n_roots][u_mask] = np_rng.uniform(
                    -1.732, 1.732, size=(int(u_mask.sum()), n_total)
                ).astype(np.float32)
            b_mask = root_kinds == 2
            if b_mask.any():
                rb = nodes[:n_roots][b_mask]
                rb = (rb + np.where(rb > 0.0, np.float32(0.8), np.float32(-0.8))) * np.float32(0.75)
                nodes[:n_roots][b_mask] = rb

        dag_edges: list[tuple[int, int]] = []
        cursor = n_roots
        inv_n_total = np.float32(1.0 / n_total)

        for t_size in tier_sizes:
            if t_size <= 0:
                continue
            src_buckets: list[list[int]] = [[], [], [], [], []]
            dst_buckets: list[list[int]] = [[], [], [], [], []]
            inter_dst: list[int] = []
            inter_p1: list[int] = []
            inter_p2: list[int] = []

            for local_i in range(t_size):
                node_idx = cursor + local_i
                k_max = min(cursor, cfg.parent_max)
                k_min = min(k_max, cfg.parent_min)
                k = k_min + int(rand() * (k_max - k_min + 1))
                parents = _sample_distinct_fast(cursor, k, rand)
                for p in parents:
                    b = int(rand() * 5.0)
                    src_buckets[b].append(p)
                    dst_buckets[b].append(local_i)
                    dag_edges.append((p, node_idx))
                if k >= 2 and rand() < 0.75:
                    i = int(rand() * k)
                    j = int(rand() * (k - 1))
                    if j >= i:
                        j += 1
                    inter_dst.append(local_i)
                    inter_p1.append(parents[i])
                    inter_p2.append(parents[j])

            src_list = src_buckets[0] + src_buckets[1] + src_buckets[2] + src_buckets[3] + src_buckets[4]
            dst_local_list = dst_buckets[0] + dst_buckets[1] + dst_buckets[2] + dst_buckets[3] + dst_buckets[4]
            counts = [len(b) for b in src_buckets]

            n_edges = len(src_list)
            edge_vals = _apply_bucketed_mechanisms(nodes[src_list], counts, np_rng, clip)

            # Tiny sparse-via-dense matmul [t_size, n_edges] @ [n_edges, n_total]
            w_mat = np.zeros((t_size, n_edges), dtype=np.float32)
            uw = np_rng.random((2, n_edges), dtype=np.float32)
            edge_w = (np.float32(0.4) + uw[0]) * np.where(uw[1] < _F05, _FM1, _F1)
            w_mat[dst_local_list, np.arange(n_edges)] = edge_w
            tier_acc = w_mat @ edge_vals

            if inter_dst:
                n_inter = len(inter_dst)
                ui = np_rng.random((2, n_inter, 1), dtype=np.float32)
                iw = (np.float32(0.3) + ui[0] * np.float32(0.9)) * np.where(ui[1] < _F05, _FM1, _F1)
                inter_vals = nodes[inter_p1] * nodes[inter_p2] * iw
                for idx_i, d_i in enumerate(inter_dst):
                    tier_acc[d_i] += inter_vals[idx_i]

            node_noise = np.float32(0.1) + np_rng.random((t_size, 1), dtype=np.float32) * np.float32(0.4)
            tier_nodes = nodes[cursor : cursor + t_size]
            tier_nodes *= node_noise
            tier_nodes += tier_acc

            # Vectorized per-node standardization across the entire tier
            means = tier_nodes.sum(axis=1, keepdims=True) * inv_n_total
            tier_nodes -= means
            stds = np.sqrt((tier_nodes * tier_nodes).sum(axis=1, keepdims=True) * inv_n_total)
            stds[(~np.isfinite(stds)) | (stds < 1e-6)] = 1.0
            tier_nodes *= np.float32(1.0) / stds
            np.maximum(tier_nodes, -clip, out=tier_nodes)
            np.minimum(tier_nodes, clip, out=tier_nodes)
            cursor += t_size

        # Select target parents directly from observed causal nodes
        tp_max = min(n_causal, cfg.target_parents_max)
        tp_min = min(tp_max, cfg.target_parents_min)
        n_target_parents = tp_min + int(rand() * (tp_max - tp_min + 1))
        target_parents_causal = sorted(_sample_distinct_fast(n_causal, n_target_parents, rand))

        perm = list(range(total_features))
        if cfg.shuffle_columns:
            py_rng.shuffle(perm)

        x_sup = np.ascontiguousarray(x_feat_major[perm, :n_sup].T, dtype=np.float32)
        x_qry = np.ascontiguousarray(x_feat_major[perm, n_sup:].T, dtype=np.float32)
        inv_perm = [0] * total_features
        for new_idx, old_idx in enumerate(perm):
            inv_perm[old_idx] = new_idx
        causal_indices = sorted(inv_perm[:n_causal])
        dummy_indices = sorted(inv_perm[n_causal:])
        target_parent_indices = sorted(inv_perm[i] for i in target_parents_causal)

        # Standardize features using ONLY support split statistics (no leakage)
        if cfg.standardize_x:
            inv_n_sup = np.float32(1.0 / n_sup)
            x_mean = x_sup.sum(axis=0) * inv_n_sup
            x_sup -= x_mean
            x_std = np.sqrt((x_sup * x_sup).sum(axis=0) * inv_n_sup)
            x_std[(~np.isfinite(x_std)) | (x_std < 1e-6)] = _F1
            inv_x_std = _F1 / x_std
            x_sup *= inv_x_std
            np.maximum(x_sup, -clip, out=x_sup)
            np.minimum(x_sup, clip, out=x_sup)
            x_qry -= x_mean
            x_qry *= inv_x_std
            np.maximum(x_qry, -clip, out=x_qry)
            np.minimum(x_qry, clip, out=x_qry)
        else:
            x_mean = np.zeros(total_features, dtype=np.float32)
            x_std = np.ones(total_features, dtype=np.float32)

        meta: dict[str, Any] = {
            "seed": task_seed,
            "target_type": target_type,
            "num_features": total_features,
            "num_causal": n_causal,
            "num_dummy": n_dummy,
            "n_support": n_sup,
            "n_query": n_qry,
            "causal_indices": causal_indices,
            "dummy_indices": dummy_indices,
            "target_parent_indices": target_parent_indices,
            "dag_edges": [(inv_perm[u], inv_perm[v]) for u, v in dag_edges],
            "noise_std_raw": eps_std,
            "x_mean": x_mean,
            "x_std": x_std,
        }

        if target_type == "regression":
            f_clean = _combine_subset_batched(nodes, target_parents_causal, py_rng, np_rng, clip)
            f_clean_norm, _, _ = _safe_standardize_1d(f_clean, clip=clip)
            eps = np_rng.standard_normal(n_total, dtype=np.float32) * eps_std
            y_raw = f_clean_norm + eps

            if cfg.standardize_y_regression:
                y_sup_raw = y_raw[:n_sup]
                y_mean = float(y_sup_raw.sum()) / n_sup
                y_sup = y_sup_raw - y_mean
                y_var = float(np.dot(y_sup, y_sup)) / n_sup
                y_std = math.sqrt(y_var) if math.isfinite(y_var) and y_var > 1e-12 else 1.0
                inv_ys = 1.0 / y_std
                y_sup *= inv_ys
                y_qry = (y_raw[n_sup:] - y_mean) * inv_ys
                oracle_qry = (f_clean_norm[n_sup:] - y_mean) * inv_ys
                noise_std_scaled = eps_std * inv_ys
            else:
                y_mean, y_std = 0.0, 1.0
                y_sup = y_raw[:n_sup].copy()
                y_qry = y_raw[n_sup:].copy()
                oracle_qry = f_clean_norm[n_sup:]
                noise_std_scaled = eps_std

            y_sup_t = torch.from_numpy(y_sup.astype(np.float32, copy=False)).unsqueeze(-1)
            y_qry_t = torch.from_numpy(y_qry.astype(np.float32, copy=False)).unsqueeze(-1)

            bayes_mse = float(noise_std_scaled * noise_std_scaled)
            yq_c = y_qry - (float(y_qry.sum()) / n_qry)
            qry_var = float(np.dot(yq_c, yq_c)) / n_qry
            bayes_r2 = float(1.0 - bayes_mse / max(qry_var, 1e-8))
            diff_o = oracle_qry - y_qry
            oracle_qry_mse = float(np.dot(diff_o, diff_o)) / n_qry
            meta.update(
                {
                    "num_classes": 1,
                    "out_dim": 1,
                    "y_mean": y_mean,
                    "y_std": y_std,
                    "noise_std": float(noise_std_scaled),
                    "bayes_optimal_mse": bayes_mse,
                    "bayes_optimal_rmse": float(noise_std_scaled),
                    "bayes_optimal_r2": bayes_r2,
                    "oracle_query_mse": oracle_qry_mse,
                }
            )
        elif target_type == "binary":
            f_clean = _combine_subset_batched(nodes, target_parents_causal, py_rng, np_rng, clip)
            f_clean_norm, _, _ = _safe_standardize_1d(f_clean, clip=clip)
            q_frac = 0.35 + rand() * 0.30
            s_sorted = np.sort(f_clean_norm[:n_sup])
            thresh = float(s_sorted[min(n_sup - 1, int(q_frac * n_sup))])
            eps = np_rng.standard_normal(n_total, dtype=np.float32) * eps_std
            y_bin = ((f_clean_norm + eps) > thresh).astype(np.float32)

            p_true_qry = _erf_approx_vec((f_clean_norm[n_sup:] - thresh) / max(eps_std, 1e-6))
            bayes_acc = float(np.maximum(p_true_qry, 1.0 - p_true_qry).mean())
            oracle_pred_acc = float(((p_true_qry > 0.5) == (y_bin[n_sup:] > 0.5)).mean())

            y_sup_t = torch.from_numpy(y_bin[:n_sup]).unsqueeze(-1)
            y_qry_t = torch.from_numpy(y_bin[n_sup:]).unsqueeze(-1)
            meta.update(
                {
                    "num_classes": 2,
                    "out_dim": 1,
                    "y_mean": 0.0,
                    "y_std": 1.0,
                    "noise_std": eps_std,
                    "bayes_optimal_acc": bayes_acc,
                    "oracle_query_acc": oracle_pred_acc,
                    "positive_rate_support": float(y_bin[:n_sup].sum()) / n_sup,
                    "positive_rate_query": float(y_bin[n_sup:].sum()) / n_qry,
                }
            )
        elif target_type == "multiclass":
            n_classes = cfg.min_classes + int(rand() * (cfg.max_classes - cfg.min_classes + 1))
            logits_clean = np.empty((n_total, n_classes), dtype=np.float32)
            for c in range(n_classes):
                fc = _combine_subset_batched(nodes, target_parents_causal, py_rng, np_rng, clip)
                fc_norm, _, _ = _safe_standardize_1d(fc, clip=clip)
                logits_clean[:, c] = fc_norm
            logits_noisy = logits_clean + np_rng.standard_normal(
                (n_total, n_classes), dtype=np.float32
            ) * eps_std
            y_cls = np.argmax(logits_noisy, axis=1).astype(np.int64)
            oracle_cls_qry = np.argmax(logits_clean[n_sup:], axis=1)
            oracle_acc = float((oracle_cls_qry == y_cls[n_sup:]).mean())

            y_sup_t = torch.from_numpy(y_cls[:n_sup])
            y_qry_t = torch.from_numpy(y_cls[n_sup:])
            meta.update(
                {
                    "num_classes": n_classes,
                    "out_dim": n_classes,
                    "y_mean": 0.0,
                    "y_std": 1.0,
                    "noise_std": eps_std,
                    "oracle_query_acc": oracle_acc,
                }
            )
        else:
            raise ValueError(f"Unsupported target_type: {target_type!r}")

        meta["generation_ms"] = (time.perf_counter() - t0) * 1000.0
        return SCMTask(
            x_support=torch.from_numpy(x_sup),
            y_support=y_sup_t,
            x_query=torch.from_numpy(x_qry),
            y_query=y_qry_t,
            metadata=meta,
        )

    def sample_batch(self, batch_size: int, **kwargs: Any) -> list[SCMTask]:
        """Sample a list of independent SCM tasks."""
        return [self.sample_task(**kwargs) for _ in range(batch_size)]

    def sample_symbolic_task(
        self,
        *,
        seed: int | None = None,
        n_support: int = 128,
        n_query: int = 128,
        input_dim: int = 2,
        noise_std: float = 0.05,
    ) -> SCMTask:
        """Sample a simple 1D/2D symbolic equation task for Gate 3 sanity warm-up."""
        if input_dim not in (1, 2):
            raise ValueError("symbolic task input_dim must be 1 or 2")
        if seed is None:
            py_rng = self._py_rng
            np_rng = self._np_rng
        else:
            py_rng = random.Random(int(seed))
            np_rng = np.random.default_rng(int(seed))

        n_total = n_support + n_query
        x = np_rng.uniform(-2.0, 2.0, size=(n_total, input_dim)).astype(np.float32)
        a = (0.5 + py_rng.random() * 1.5) * (1.0 if py_rng.random() < 0.5 else -1.0)
        b = 0.5 + py_rng.random() * 2.0
        c = py_rng.random() * _TWO_PI - math.pi
        kind = int(py_rng.random() * 4.0)

        if input_dim == 1:
            x0 = x[:, 0]
            if kind == 0:
                y_clean = a * x0 + 0.5 * (x0 * x0)
            elif kind == 1:
                y_clean = a * np.sin(b * x0 + c)
            elif kind == 2:
                y_clean = 0.3 * (x0 * x0 * x0) - a * x0
            else:
                y_clean = np.sin(b * x0) + 0.4 * (x0 * x0)
        else:
            x0, x1 = x[:, 0], x[:, 1]
            if kind == 0:
                y_clean = a * x0 + 0.7 * x1 + 0.5 * x0 * x1
            elif kind == 1:
                y_clean = np.sin(b * x0) + a * np.cos(b * x1 + c)
            elif kind == 2:
                y_clean = 0.4 * (x0 * x0) - 0.4 * (x1 * x1) + a * x0
            else:
                y_clean = np.sin(x0 * x1) + 0.5 * a * (x0 + x1)

        y_clean, _, _ = _safe_standardize_1d(y_clean.astype(np.float32))
        y_raw = y_clean + np_rng.standard_normal(n_total, dtype=np.float32) * noise_std
        y_sup_raw = y_raw[:n_support]
        y_mean = float(y_sup_raw.sum()) / n_support
        y_sup = y_sup_raw - y_mean
        y_var = float(np.dot(y_sup, y_sup)) / n_support
        y_std = math.sqrt(y_var) if math.isfinite(y_var) and y_var > 1e-12 else 1.0
        y_sup *= 1.0 / y_std
        y_qry = (y_raw[n_support:] - y_mean) * (1.0 / y_std)
        scaled_noise = noise_std / y_std

        meta = {
            "target_type": "regression",
            "symbolic": True,
            "symbolic_kind": kind,
            "num_features": input_dim,
            "num_causal": input_dim,
            "num_dummy": 0,
            "out_dim": 1,
            "num_classes": 1,
            "causal_indices": list(range(input_dim)),
            "dummy_indices": [],
            "noise_std": scaled_noise,
            "bayes_optimal_mse": float(scaled_noise * scaled_noise),
        }
        return SCMTask(
            x_support=torch.from_numpy(x[:n_support]),
            y_support=torch.from_numpy(y_sup).unsqueeze(-1),
            x_query=torch.from_numpy(x[n_support:]),
            y_query=torch.from_numpy(y_qry).unsqueeze(-1),
            metadata=meta,
        )
