"""Outer-loop meta-training script for MetaNN CreatorModel.

Supports:
- ``--mode symbolic``: Fast Gate 3A sanity warm-up on 1D/2D symbolic math equations.
- ``--mode scm``: Full tabular SCM meta-training across regression, binary, and multiclass.
- ``--no_reverse_edges``: Ablation flag disabling reverse-edge error message passing.
- ``--resume``: Cleanly resume from ``artifacts/checkpoints/<run_name>/latest.pt``.

Logs structured metrics (JSONL + CSV) and saves best/latest checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.arch.fx_graph import DAGGraph, trace_to_dag
from src.arch.zoo_generator import ArchSpec, ArchZooSplit
from src.config import MetaTrainConfig, SCMConfig
from src.data.scm_generator import SCMTask, SCMTaskGenerator
from src.model.creator import CreatorModel


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_query_loss(
    logits: torch.Tensor,
    y_true: torch.Tensor,
    target_type: str,
    smooth_l1_beta: float = 1.0,
) -> torch.Tensor:
    """Task-appropriate outer-loop query loss resistant to outlier SCM spikes."""
    if target_type == "regression":
        y = y_true.to(device=logits.device, dtype=logits.dtype)
        if y.ndim == 1:
            y = y.unsqueeze(-1)
        return F.smooth_l1_loss(logits, y, beta=smooth_l1_beta)
    if target_type == "binary":
        y = y_true.to(device=logits.device, dtype=logits.dtype)
        if y.ndim == 1:
            y = y.unsqueeze(-1)
        return F.binary_cross_entropy_with_logits(logits, y)
    if target_type == "multiclass":
        return F.cross_entropy(logits, y_true.long().to(logits.device))
    raise ValueError(f"Unsupported target_type: {target_type!r}")


def get_cosine_lr(
    step: int,
    total_steps: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    """Linear warmup followed by cosine annealing."""
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * float(step + 1) / float(warmup_steps)
    if total_steps <= warmup_steps:
        return max_lr
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def compute_dummy_causal_ratio(
    params: dict[str, torch.Tensor],
    dag: DAGGraph,
    causal_indices: list[int],
    dummy_indices: list[int],
) -> float | None:
    """Compute ratio of mean L2 norm of dummy columns vs causal columns in first Linear layer."""
    if not causal_indices or not dummy_indices:
        return None
    linear_nodes = [i for i, op in enumerate(dag.node_ops) if op == "linear"]
    if not linear_nodes:
        return None
    first_node = min(linear_nodes, key=lambda idx: float(dag.node_features[idx, 5].item()))
    w_name = None
    for pn in dag.node_param_names.get(first_node, []):
        if pn.endswith(".weight") and pn in params and params[pn].ndim == 2:
            w_name = pn
            break
    if w_name is None:
        return None
    w = params[w_name].detach().float()
    if max(max(causal_indices), max(dummy_indices)) >= w.shape[1]:
        return None
    col_norms = w.norm(dim=0)  # [in_dim]
    dummy_norm = float(col_norms[dummy_indices].mean().item())
    causal_norm = float(col_norms[causal_indices].mean().item())
    if causal_norm < 1e-8:
        return None
    return dummy_norm / causal_norm


class ChildDAGCache:
    """Bounded LRU cache of instantiated & FX-traced (child_module, dag) pairs."""

    def __init__(self, device: torch.device, max_items: int = 256) -> None:
        self.device = device
        self.max_items = max_items
        self._cache: OrderedDict[tuple[str, int, int], tuple[nn.Module, DAGGraph, int]] = OrderedDict()

    def get(self, spec: ArchSpec, in_dim: int, out_dim: int) -> tuple[nn.Module, DAGGraph, int]:
        key = (spec.arch_id, in_dim, out_dim)
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            return hit
        mod = spec.build(in_dim=in_dim, out_dim=out_dim).to(self.device)
        mod.eval()
        _, dag = trace_to_dag(mod, in_dim=in_dim)
        dag = dag.to(self.device)
        n_params = sum(p.numel() for p in mod.parameters())
        entry = (mod, dag, n_params)
        self._cache[key] = entry
        if len(self._cache) > self.max_items:
            self._cache.popitem(last=False)
        return entry


class StratifiedArchSampler:
    """Samples architectures uniformly across all 6 families to prevent family skew."""

    def __init__(self, specs: list[ArchSpec], seed: int = 42) -> None:
        self._rng = random.Random(seed)
        self.by_family: dict[str, list[ArchSpec]] = {}
        for s in specs:
            self.by_family.setdefault(s.family, []).append(s)
        self.families = sorted(self.by_family.keys())

    def sample(self) -> ArchSpec:
        fam = self.families[int(self._rng.random() * len(self.families))]
        pool = self.by_family[fam]
        return pool[int(self._rng.random() * len(pool))]


def build_val_set(
    test_specs: list[ArchSpec],
    mode: str,
    num_val_tasks: int,
    seed: int = 12345,
) -> list[tuple[ArchSpec, SCMTask]]:
    """Build a deterministic validation suite on strictly unseen held-out test architectures."""
    rng = random.Random(seed)
    gen = SCMTaskGenerator(SCMConfig(), seed=seed)
    sampler = StratifiedArchSampler(test_specs, seed=seed)
    items: list[tuple[ArchSpec, SCMTask]] = []
    for i in range(num_val_tasks):
        spec = sampler.sample()
        if mode == "symbolic":
            dim = 1 if (i % 2 == 0) else 2
            task = gen.sample_symbolic_task(seed=seed + 1000 + i, input_dim=dim)
        else:
            tt = ("regression", "binary", "multiclass")[i % 3]
            task = gen.sample_task(seed=seed + 1000 + i, target_type=tt)
        items.append((spec, task))
    return items


@torch.no_grad()
def evaluate_creator(
    creator: CreatorModel,
    val_set: list[tuple[ArchSpec, SCMTask]],
    cache: ChildDAGCache,
    k_steps: int,
    device: torch.device,
    use_bf16: bool,
    use_reverse_edges: bool,
    smooth_l1_beta: float,
) -> dict[str, Any]:
    """Evaluate CreatorModel in strict zero-grad mode on unseen architectures & tasks."""
    was_training = creator.training
    creator.eval()
    sum_losses = [0.0] * (k_steps + 1)
    dummy_ratios_0: list[float] = []
    dummy_ratios_k: list[float] = []
    mono_count = 0
    n_items = len(val_set)
    per_family_drop: dict[str, list[float]] = {}

    # Also track task-type-separated query losses for SCM mode
    type_l0: dict[str, list[float]] = {}
    type_lk: dict[str, list[float]] = {}

    try:
        for spec, task in val_set:
            meta = task.metadata
            tt = meta["target_type"]
            in_dim = meta["num_features"]
            out_dim = meta["out_dim"]
            n_classes = meta["num_classes"]
            child, dag, _ = cache.get(spec, in_dim, out_dim)

            x_s = task.x_support.to(device)
            y_s = task.y_support.to(device)
            x_q = task.x_query.to(device)
            y_q = task.y_query.to(device)

            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=(use_bf16 and device.type == "cuda"),
            ):
                out = creator(
                    child_module=child,
                    dag=dag,
                    x_support=x_s,
                    y_support=y_s,
                    num_steps=k_steps,
                    target_type=tt,
                    num_classes=n_classes,
                    use_reverse_edges=use_reverse_edges,
                    return_all_weights=True,
                )
                losses_k: list[float] = []
                for k in range(k_steps + 1):
                    y_q_hat = functional_call(child, out.weights_per_step[k], (x_q,))
                    l_k = compute_query_loss(
                        y_q_hat, y_q, target_type=tt, smooth_l1_beta=smooth_l1_beta
                    )
                    val_lk = float(l_k.float().item())
                    losses_k.append(val_lk)
                    sum_losses[k] += val_lk

            is_mono = all(losses_k[i] > losses_k[i + 1] for i in range(k_steps))
            if is_mono:
                mono_count += 1
            drop_ratio = (losses_k[0] - losses_k[-1]) / max(losses_k[0], 1e-8)
            per_family_drop.setdefault(spec.family, []).append(drop_ratio)
            type_l0.setdefault(tt, []).append(losses_k[0])
            type_lk.setdefault(tt, []).append(losses_k[-1])

            r0 = compute_dummy_causal_ratio(
                out.weights_per_step[0], dag, meta["causal_indices"], meta["dummy_indices"]
            )
            rk = compute_dummy_causal_ratio(
                out.weights_per_step[-1], dag, meta["causal_indices"], meta["dummy_indices"]
            )
            if r0 is not None:
                dummy_ratios_0.append(r0)
            if rk is not None:
                dummy_ratios_k.append(rk)
    finally:
        if was_training:
            creator.train()

    mean_losses = [s / max(n_items, 1) for s in sum_losses]
    mean_drop = (mean_losses[0] - mean_losses[-1]) / max(mean_losses[0], 1e-8)
    metrics: dict[str, Any] = {
        "val_L": mean_losses,
        "val_drop_ratio": mean_drop,
        "val_strict_mono_frac": mono_count / max(n_items, 1),
        "val_mean_mono": all(mean_losses[i] > mean_losses[i + 1] for i in range(k_steps)),
        "val_dummy_causal_ratio_0": (
            sum(dummy_ratios_0) / len(dummy_ratios_0) if dummy_ratios_0 else None
        ),
        "val_dummy_causal_ratio_K": (
            sum(dummy_ratios_k) / len(dummy_ratios_k) if dummy_ratios_k else None
        ),
        "val_family_drop": {
            f: round(sum(v) / len(v), 4) for f, v in sorted(per_family_drop.items())
        },
        "val_type_summary": {
            tt: {
                "L0": round(sum(type_l0[tt]) / len(type_l0[tt]), 4),
                "LK": round(sum(type_lk[tt]) / len(type_lk[tt]), 4),
            }
            for tt in sorted(type_l0.keys())
        },
    }
    return metrics


class MetricsLogger:
    """Append-only structured JSONL + CSV logger."""

    def __init__(self, log_dir: Path, run_name: str, resume: bool = False) -> None:
        log_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = log_dir / f"{run_name}.jsonl"
        self.csv_path = log_dir / f"{run_name}.csv"
        self._csv_header_written = resume and self.csv_path.exists() and self.csv_path.stat().st_size > 0
        self._csv_fields: list[str] = []
        if self._csv_header_written:
            with self.csv_path.open("r", encoding="utf-8") as f:
                first_line = f.readline().strip()
                if first_line:
                    self._csv_fields = first_line.split(",")

    def log(self, row: dict[str, Any]) -> None:
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

        # Flatten scalar fields for CSV plotting
        flat: dict[str, Any] = {}
        for k, v in row.items():
            if isinstance(v, (int, float, str, bool)) or v is None:
                flat[k] = v
            elif isinstance(v, list) and all(isinstance(x, (int, float)) for x in v):
                for i, x in enumerate(v):
                    flat[f"{k}_{i}"] = x

        if not self._csv_header_written:
            self._csv_fields = list(flat.keys())
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self._csv_fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerow(flat)
            self._csv_header_written = True
        else:
            with self.csv_path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self._csv_fields, extrasaction="ignore")
                writer.writerow(flat)


def save_checkpoint(
    path: Path,
    creator: CreatorModel,
    optimizer: torch.optim.Optimizer,
    step: int,
    best_val_lk: float,
    cfg: MetaTrainConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "best_val_lk": best_val_lk,
            "model_state": creator.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "config": cfg.__dict__,
        },
        path,
    )


def train(cfg: MetaTrainConfig, resume: bool = False) -> dict[str, Any]:
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = bool(cfg.bf16 and device.type == "cuda")

    split = ArchZooSplit.load(REPO_ROOT / cfg.zoo_split_path)
    train_sampler = StratifiedArchSampler(split.train, seed=cfg.seed)
    scm_gen = SCMTaskGenerator(SCMConfig(), seed=cfg.seed)
    val_set = build_val_set(split.test, cfg.mode, cfg.num_val_tasks, seed=12345)
    child_cache = ChildDAGCache(device=device, max_items=256)

    creator = CreatorModel().to(device)
    optimizer = torch.optim.AdamW(
        creator.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        fused=(device.type == "cuda"),
    )

    ckpt_dir = Path(REPO_ROOT) / cfg.ckpt_dir / cfg.run_name
    log_dir = Path(REPO_ROOT) / cfg.log_dir
    logger = MetricsLogger(log_dir, cfg.run_name, resume=resume)

    start_step = 0
    best_val_lk = float("inf")
    latest_ckpt = ckpt_dir / "latest.pt"
    if resume and latest_ckpt.exists():
        payload = torch.load(latest_ckpt, map_location=device, weights_only=False)
        creator.load_state_dict(payload["model_state"])
        optimizer.load_state_dict(payload["optimizer_state"])
        start_step = int(payload["step"])
        best_val_lk = float(payload.get("best_val_lk", float("inf")))
        print(f"[RESUME] Loaded {latest_ckpt} at step={start_step}, best_val_LK={best_val_lk:.4f}")

    counts = creator.component_param_counts()
    print(
        f"[TRAIN START] run={cfg.run_name} mode={cfg.mode} device={device} bf16={use_bf16} "
        f"rev_edges={cfg.use_reverse_edges} params={counts['total']:,} "
        f"steps={start_step}->{cfg.steps} meta_bs={cfg.meta_batch_size} "
        f"grad_accum={cfg.grad_accum_steps} K={cfg.k_steps}"
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # Initial step-0 validation snapshot when starting fresh
    last_val: dict[str, Any] = {}
    if start_step == 0:
        last_val = evaluate_creator(
            creator,
            val_set,
            child_cache,
            cfg.k_steps,
            device,
            use_bf16,
            cfg.use_reverse_edges,
            cfg.smooth_l1_beta,
        )
        print(
            f"[VAL step=   0] L={[round(v, 4) for v in last_val['val_L']]} "
            f"drop={last_val['val_drop_ratio']*100:+.1f}% "
            f"mono={last_val['val_mean_mono']} "
            f"(strict={last_val['val_strict_mono_frac']*100:.0f}%)"
        )
        logger.log(
            {
                "event": "val",
                "step": 0,
                "mode": cfg.mode,
                "train_L": [None] * (cfg.k_steps + 1),
                "train_loss": None,
                "val_L": [round(v, 5) for v in last_val["val_L"]],
                "val_drop_ratio": round(last_val["val_drop_ratio"], 5),
                "val_mean_mono": last_val["val_mean_mono"],
                "val_strict_mono_frac": round(last_val["val_strict_mono_frac"], 4),
                "val_dummy_causal_ratio_0": last_val["val_dummy_causal_ratio_0"],
                "val_dummy_causal_ratio_K": last_val["val_dummy_causal_ratio_K"],
                "lr": cfg.lr,
                "grad_norm": None,
                "step_ms": None,
                "peak_vram_gb": (
                    round(torch.cuda.max_memory_allocated(device) / (1024**3), 4)
                    if device.type == "cuda"
                    else 0.0
                ),
            }
        )

    creator.train()
    K = cfg.k_steps
    effective_batch = cfg.meta_batch_size * cfg.grad_accum_steps
    rolling_step_ms: list[float] = []
    rolling_l = [0.0] * (K + 1)
    rolling_meta = 0.0
    rolling_n = 0
    nan_skips = 0

    for step in range(start_step + 1, cfg.steps + 1):
        t0 = time.perf_counter()
        lr = get_cosine_lr(step - 1, cfg.steps, cfg.lr, cfg.min_lr, cfg.warmup_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_losses_acc = [0.0] * (K + 1)
        step_meta_val = 0.0
        step_valid_count = 0

        for _accum in range(cfg.grad_accum_steps):
            micro_loss = torch.zeros((), device=device, dtype=torch.float32)
            micro_valid = 0

            for _b in range(cfg.meta_batch_size):
                spec = train_sampler.sample()
                if cfg.mode == "symbolic":
                    dim = 1 if (random.random() < 0.5) else 2
                    task = scm_gen.sample_symbolic_task(input_dim=dim)
                else:
                    task = scm_gen.sample_task()

                meta = task.metadata
                tt = meta["target_type"]
                in_dim = meta["num_features"]
                out_dim = meta["out_dim"]
                n_classes = meta["num_classes"]
                child, dag, n_params = child_cache.get(spec, in_dim, out_dim)

                x_s = task.x_support.to(device)
                y_s = task.y_support.to(device)
                x_q = task.x_query.to(device)
                y_q = task.y_query.to(device)

                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=use_bf16,
                ):
                    out = creator(
                        child_module=child,
                        dag=dag,
                        x_support=x_s,
                        y_support=y_s,
                        num_steps=K,
                        target_type=tt,
                        num_classes=n_classes,
                        use_reverse_edges=cfg.use_reverse_edges,
                        return_all_weights=True,
                    )
                    item_loss = torch.zeros((), device=device, dtype=torch.float32)
                    item_lk_tensors: list[torch.Tensor] = []
                    for k in range(K + 1):
                        y_q_hat = functional_call(child, out.weights_per_step[k], (x_q,))
                        l_k = compute_query_loss(
                            y_q_hat,
                            y_q,
                            target_type=tt,
                            smooth_l1_beta=cfg.smooth_l1_beta,
                        ).float()
                        item_lk_tensors.append(l_k.detach())
                        weight = cfg.w_0 if k == 0 else (cfg.gamma ** (K - k))
                        item_loss = item_loss + weight * l_k
                        if k >= 1:
                            # Per-parameter mean ||Delta W_k||_2^2 for scale invariance across 5K-100K archs
                            dw_mean = out.delta_l2_per_step[k - 1].float() / max(n_params, 1)
                            item_loss = item_loss + cfg.lambda_dw * dw_mean

                if torch.isfinite(item_loss):
                    micro_loss = micro_loss + item_loss
                    micro_valid += 1
                    item_lk_vals = torch.stack(item_lk_tensors).tolist()
                    for k in range(K + 1):
                        step_losses_acc[k] += item_lk_vals[k]
                else:
                    nan_skips += 1

            if micro_valid > 0:
                scaled_loss = micro_loss / float(effective_batch)
                scaled_loss.backward()
                step_meta_val += float(micro_loss.detach().item())
                step_valid_count += micro_valid

        if step_valid_count > 0:
            grad_norm_t = torch.nn.utils.clip_grad_norm_(creator.parameters(), cfg.grad_clip)
            grad_norm = float(grad_norm_t.item())
            if math.isfinite(grad_norm):
                optimizer.step()
            else:
                optimizer.zero_grad(set_to_none=True)
                nan_skips += 1
        else:
            grad_norm = 0.0

        if device.type == "cuda":
            torch.cuda.synchronize()
        step_ms = (time.perf_counter() - t0) * 1000.0
        rolling_step_ms.append(step_ms)

        if step_valid_count > 0:
            for k in range(K + 1):
                rolling_l[k] += step_losses_acc[k] / step_valid_count
            rolling_meta += step_meta_val / step_valid_count
            rolling_n += 1

        # Console + train log
        if step % cfg.log_every == 0 or step == 1 or step == cfg.steps:
            avg_l = [v / max(rolling_n, 1) for v in rolling_l]
            avg_meta = rolling_meta / max(rolling_n, 1)
            avg_ms = sum(rolling_step_ms) / max(len(rolling_step_ms), 1)
            drop_tr = (avg_l[0] - avg_l[-1]) / max(avg_l[0], 1e-8)
            peak_gb = (
                torch.cuda.max_memory_allocated(device) / (1024**3)
                if device.type == "cuda"
                else 0.0
            )
            print(
                f"[step {step:5d}/{cfg.steps}] meta={avg_meta:.4f} "
                f"L={[round(v, 4) for v in avg_l]} drop={drop_tr*100:+.1f}% "
                f"gnorm={grad_norm:.3f} lr={lr:.2e} {avg_ms:.0f}ms/step "
                f"vram={peak_gb:.3f}GB nan_skip={nan_skips}"
            )
            logger.log(
                {
                    "event": "train",
                    "step": step,
                    "mode": cfg.mode,
                    "train_loss": round(avg_meta, 5),
                    "train_L": [round(v, 5) for v in avg_l],
                    "train_drop_ratio": round(drop_tr, 5),
                    "lr": round(lr, 8),
                    "grad_norm": round(grad_norm, 5),
                    "step_ms": round(avg_ms, 2),
                    "peak_vram_gb": round(peak_gb, 4),
                    "nan_skips": nan_skips,
                }
            )
            rolling_step_ms.clear()
            rolling_l = [0.0] * (K + 1)
            rolling_meta = 0.0
            rolling_n = 0

        # Validation + best checkpoint
        if step % cfg.eval_every == 0 or step == cfg.steps:
            last_val = evaluate_creator(
                creator,
                val_set,
                child_cache,
                K,
                device,
                use_bf16,
                cfg.use_reverse_edges,
                cfg.smooth_l1_beta,
            )
            val_lk = last_val["val_L"][-1]
            peak_gb = (
                torch.cuda.max_memory_allocated(device) / (1024**3)
                if device.type == "cuda"
                else 0.0
            )
            dc0 = last_val["val_dummy_causal_ratio_0"]
            dck = last_val["val_dummy_causal_ratio_K"]
            dc_str = (
                f" dummy/causal={dc0:.3f}->{dck:.3f}"
                if (dc0 is not None and dck is not None)
                else ""
            )
            print(
                f"[VAL step={step:5d}] L={[round(v, 4) for v in last_val['val_L']]} "
                f"drop={last_val['val_drop_ratio']*100:+.1f}% "
                f"mono={last_val['val_mean_mono']} "
                f"(strict={last_val['val_strict_mono_frac']*100:.0f}%){dc_str} "
                f"vram={peak_gb:.3f}GB"
            )
            print(f"    families drop: {last_val['val_family_drop']}")
            if cfg.mode == "scm":
                print(f"    types: {last_val['val_type_summary']}")

            logger.log(
                {
                    "event": "val",
                    "step": step,
                    "mode": cfg.mode,
                    "val_L": [round(v, 5) for v in last_val["val_L"]],
                    "val_drop_ratio": round(last_val["val_drop_ratio"], 5),
                    "val_mean_mono": last_val["val_mean_mono"],
                    "val_strict_mono_frac": round(last_val["val_strict_mono_frac"], 4),
                    "val_dummy_causal_ratio_0": dc0,
                    "val_dummy_causal_ratio_K": dck,
                    "val_family_drop": last_val["val_family_drop"],
                    "val_type_summary": last_val["val_type_summary"],
                    "lr": round(lr, 8),
                    "grad_norm": round(grad_norm, 5),
                    "peak_vram_gb": round(peak_gb, 4),
                    "nan_skips": nan_skips,
                }
            )
            if val_lk < best_val_lk:
                best_val_lk = val_lk
                save_checkpoint(ckpt_dir / "best.pt", creator, optimizer, step, best_val_lk, cfg)
                print(f"    -> saved new best checkpoint (val_L{K}={best_val_lk:.4f})")

        if step % cfg.save_every == 0 or step == cfg.steps:
            save_checkpoint(latest_ckpt, creator, optimizer, step, best_val_lk, cfg)

    summary = {
        "run_name": cfg.run_name,
        "mode": cfg.mode,
        "steps": cfg.steps,
        "best_val_lk": best_val_lk,
        "final_val": last_val,
        "nan_skips": nan_skips,
        "peak_vram_gb": (
            torch.cuda.max_memory_allocated(device) / (1024**3)
            if device.type == "cuda"
            else 0.0
        ),
    }
    with (log_dir / f"{cfg.run_name}_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def parse_args() -> tuple[MetaTrainConfig, bool]:
    parser = argparse.ArgumentParser(description="Outer-loop meta-training for MetaNN Creator.")
    parser.add_argument("--mode", choices=["symbolic", "scm"], default="scm")
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--meta_batch_size", type=int, default=4)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--k_steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min_lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--warmup_steps", type=int, default=None)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--w_0", type=float, default=0.25)
    parser.add_argument("--gamma", type=float, default=0.8)
    parser.add_argument("--lambda_dw", type=float, default=1e-4)
    parser.add_argument("--smooth_l1_beta", type=float, default=1.0)
    parser.add_argument("--eval_every", type=int, default=None)
    parser.add_argument("--save_every", type=int, default=None)
    parser.add_argument("--log_every", type=int, default=None)
    parser.add_argument("--num_val_tasks", type=int, default=24)
    parser.add_argument("--no_reverse_edges", action="store_true")
    parser.add_argument("--no_bf16", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    is_sym = args.mode == "symbolic"
    cfg = MetaTrainConfig(
        mode=args.mode,
        run_name=args.run_name or ("gate3a_symbolic" if is_sym else "scm_baseline"),
        steps=args.steps if args.steps is not None else (600 if is_sym else 5000),
        meta_batch_size=args.meta_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        k_steps=args.k_steps,
        lr=args.lr,
        min_lr=args.min_lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps if args.warmup_steps is not None else (40 if is_sym else 150),
        grad_clip=args.grad_clip,
        w_0=args.w_0,
        gamma=args.gamma,
        lambda_dw=args.lambda_dw,
        smooth_l1_beta=args.smooth_l1_beta,
        eval_every=args.eval_every if args.eval_every is not None else (100 if is_sym else 250),
        save_every=args.save_every if args.save_every is not None else (300 if is_sym else 500),
        log_every=args.log_every if args.log_every is not None else (25 if is_sym else 50),
        num_val_tasks=args.num_val_tasks,
        use_reverse_edges=not args.no_reverse_edges,
        bf16=not args.no_bf16,
        seed=args.seed,
    )
    return cfg, args.resume


if __name__ == "__main__":
    config, do_resume = parse_args()
    train(config, resume=do_resume)
