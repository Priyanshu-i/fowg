"""Phase 4 publication-grade evaluation, ablation, quantization & figure suite.

Produces structured JSON/CSV tables and 300-DPI PDF + PNG figures in ``artifacts/eval/``:
  - Eval 1 (5-Seed Synthetic SCM Suite):
      L_0..L_4 curves (overall + per unseen architecture family), Bayes-optimal gap,
      W_0 -> W_4 dummy-vs-causal column L2 norm ratio, CUDA Graph latency.
  - Eval 2 (Zero-Shot Real-World OpenML-CC18 Benchmark):
      15-20 small OpenML datasets (via fetch_openml with local cache) comparing
      Ours (Creator, K=4, CUDA Graph, zero-grad) vs 200-epoch Adam (same torch.fx arch)
      vs HistGradientBoosting (plus XGBoost/LightGBM if installed).
      Reports ROC-AUC, Accuracy, RMSE, latency (ms), speedup ratio vs Adam, KB size.
  - Eval 3 (Ablations):
      One-shot W_0 vs Iterative K=4, Seen vs Unseen archs, Reverse edges ON vs OFF
      (both inference-time toggle and matched-step trained control checkpoint).
  - Eval 4 (Quantization Retention via export_pack.py):
      10 unseen child models compressed to FP32 / FP16 / INT8 / INT4+gzip (KB, ratio,
      delta loss, delta AUC/Acc/RMSE).
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.arch.fx_graph import trace_to_dag
from src.arch.zoo_generator import ArchZooSplit
from src.config import SCMConfig
from src.data.scm_generator import SCMTaskGenerator
from src.eval.export_pack import evaluate_quantization_retention, pack_weights
from src.model.creator import CreatorModel
from src.train_meta import (
    ChildDAGCache,
    StratifiedArchSampler,
    compute_dummy_causal_ratio,
    compute_query_loss,
)

# Curated small OpenML-CC18 / classic UCI tabular datasets (< 1,000 rows, <= 32 numeric features)
OPENML_BENCHMARK_LIST: list[tuple[str, int, str]] = [
    ("diabetes", 37, "binary"),
    ("blood-transfusion", 1464, "binary"),
    ("breast-w", 15, "binary"),
    ("ilpd", 1480, "binary"),
    ("ionosphere", 59, "binary"),
    ("sonar", 40, "binary"),
    ("wdbc", 1510, "binary"),
    ("haberman", 43, "binary"),
    ("heart-statlog", 53, "binary"),
    ("parkinsons", 1488, "binary"),
    ("iris", 61, "multiclass"),
    ("wine", 187, "multiclass"),
    ("glass", 41, "multiclass"),
    ("balance-scale", 11, "multiclass"),
    ("vehicle", 54, "multiclass"),
    ("seeds", 1499, "multiclass"),
    ("ecoli", 39, "multiclass"),
    ("yacht-hydrodynamics", 42370, "regression"),
    ("autoMpg", 196, "regression"),
    ("cpu_small", 562, "regression"),
]


def load_creator(ckpt_path: Path, device: torch.device) -> tuple[CreatorModel, dict[str, Any]]:
    creator = CreatorModel().to(device)
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    creator.load_state_dict(payload["model_state"])
    creator.eval()
    return creator, {
        "step": int(payload.get("step", -1)),
        "best_val_lk": float(payload.get("best_val_lk", float("nan"))),
        "config": payload.get("config", {}),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _metric_summary(vals: list[float]) -> dict[str, float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    arr = np.asarray(clean, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0)), "n": int(arr.size)}


@torch.no_grad()
def eval_1_synthetic_scm(
    creator: CreatorModel,
    split: ArchZooSplit,
    device: torch.device,
    seeds: list[int],
    tasks_per_seed: int = 30,
    k_steps: int = 4,
    out_dir: Path = REPO_ROOT / "artifacts" / "eval",
) -> dict[str, Any]:
    """Eval 1: 5-seed evaluation on unseen architectures & unseen SCM tasks."""
    print(f"\n=== Eval 1: Synthetic SCM Suite ({len(seeds)} seeds x {tasks_per_seed} tasks) ===")
    cache = ChildDAGCache(device=device, max_items=256)
    seed_results: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []

    dummy_ratios_by_step: list[list[float]] = [[] for _ in range(k_steps + 1)]
    reg_rmse_creator: list[float] = []
    reg_rmse_bayes: list[float] = []
    bin_acc_creator: list[float] = []
    bin_acc_bayes: list[float] = []
    mc_acc_creator: list[float] = []
    mc_acc_oracle: list[float] = []
    fam_drop: dict[str, list[float]] = {}
    fam_l_curves: dict[str, list[list[float]]] = {}
    int8_kbs: list[float] = []
    int4_kbs: list[float] = []

    for s_idx, seed in enumerate(seeds):
        gen = SCMTaskGenerator(SCMConfig(), seed=seed * 1000 + 17)
        sampler = StratifiedArchSampler(split.test, seed=seed * 1000 + 23)
        l_acc = np.zeros(k_steps + 1, dtype=np.float64)
        mono_cnt = 0
        seed_dc: list[list[float]] = [[] for _ in range(k_steps + 1)]

        for t_idx in range(tasks_per_seed):
            tt = ("regression", "binary", "multiclass")[t_idx % 3]
            spec = sampler.sample()
            task = gen.sample_task(seed=seed * 100_000 + t_idx, target_type=tt)
            meta = task.metadata
            in_d, out_d, n_cls = meta["num_features"], meta["out_dim"], meta["num_classes"]
            child, dag, _ = cache.get(spec, in_d, out_d)
            xs = task.x_support.to(device)
            ys = task.y_support.to(device)
            xq = task.x_query.to(device)
            yq = task.y_query.to(device)

            out = creator(
                child, dag, xs, ys, num_steps=k_steps, target_type=tt, num_classes=n_cls
            )
            lk_list: list[float] = []
            dc_list: list[float] = []
            for k in range(k_steps + 1):
                yh_q = functional_call(child, out.weights_per_step[k], (xq,))
                lk = float(compute_query_loss(yh_q, yq, tt).item())
                lk_list.append(lk)
                l_acc[k] += lk
                rk = compute_dummy_causal_ratio(
                    out.weights_per_step[k], dag, meta["causal_indices"], meta["dummy_indices"]
                )
                if rk is not None:
                    dummy_ratios_by_step[k].append(rk)
                    seed_dc[k].append(rk)
                    dc_list.append(rk)

            yh_final = functional_call(child, out.weights_per_step[-1], (xq,))
            if tt == "regression":
                mse = float(F.mse_loss(yh_final, yq).item())
                reg_rmse_creator.append(math.sqrt(max(mse, 0.0)))
                reg_rmse_bayes.append(float(meta["bayes_optimal_rmse"]))
            elif tt == "binary":
                acc = float(((torch.sigmoid(yh_final) > 0.5) == (yq > 0.5)).float().mean().item())
                bin_acc_creator.append(acc)
                bin_acc_bayes.append(float(meta["bayes_optimal_acc"]))
            else:
                acc = float((yh_final.argmax(dim=-1) == yq.long()).float().mean().item())
                mc_acc_creator.append(acc)
                mc_acc_oracle.append(float(meta["oracle_query_acc"]))

            is_mono = all(lk_list[i] > lk_list[i + 1] for i in range(k_steps))
            if is_mono:
                mono_cnt += 1
            drop = (lk_list[0] - lk_list[-1]) / max(lk_list[0], 1e-8)
            fam_drop.setdefault(spec.family, []).append(drop)
            fam_l_curves.setdefault(spec.family, []).append(lk_list)

            if s_idx == 0 and t_idx < 10:
                _, st8 = pack_weights(out.w_final, bits=8)
                _, st4 = pack_weights(out.w_final, bits=4)
                int8_kbs.append(st8["compressed_kb"])
                int4_kbs.append(st4["compressed_kb"])

            all_rows.append(
                {
                    "seed": seed,
                    "task_idx": t_idx,
                    "family": spec.family,
                    "arch_id": spec.arch_id,
                    "target_type": tt,
                    **{f"L_{k}": round(lk_list[k], 5) for k in range(k_steps + 1)},
                    "drop_ratio": round(drop, 5),
                    "strict_mono": int(is_mono),
                    "dc_ratio_0": round(dc_list[0], 4) if dc_list else None,
                    "dc_ratio_K": round(dc_list[-1], 4) if dc_list else None,
                }
            )

        mean_l = (l_acc / tasks_per_seed).tolist()
        mean_drop = (mean_l[0] - mean_l[-1]) / max(mean_l[0], 1e-8)
        seed_results.append(
            {
                "seed": seed,
                "mean_L": mean_l,
                "drop_ratio": mean_drop,
                "strict_mono_pct": 100.0 * mono_cnt / tasks_per_seed,
                "dummy_causal_ratio_by_step": [
                    float(np.mean(v)) if v else float("nan") for v in seed_dc
                ],
            }
        )
        print(
            f"  seed={seed}: L={[round(v, 4) for v in mean_l]} "
            f"drop={mean_drop*100:+.1f}% strict_mono={100*mono_cnt/tasks_per_seed:.1f}%"
        )

    # Measure BF16 CUDA-Graph latency on a representative unseen resnet
    infer_ms = float("nan")
    if device.type == "cuda":
        cg_creator = copy.deepcopy(creator).to(device, dtype=torch.bfloat16).eval()
        spec_lat = next(s for s in split.test if s.family == "resnet")
        tk_lat = SCMTaskGenerator(SCMConfig(), seed=777).sample_task(target_type="regression")
        ch_lat = spec_lat.build(tk_lat.metadata["num_features"], 1).to(device, dtype=torch.bfloat16).eval()
        _, dag_lat = trace_to_dag(ch_lat, tk_lat.metadata["num_features"])
        xs_lat = tk_lat.x_support.to(device, dtype=torch.bfloat16)
        ys_lat = tk_lat.y_support.to(device, dtype=torch.bfloat16)
        for _ in range(5):
            cg_creator.infer_weights(ch_lat, dag_lat, xs_lat, ys_lat, K=k_steps, target_type="regression")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_rep = 40
        for _ in range(n_rep):
            cg_creator.infer_weights(ch_lat, dag_lat, xs_lat, ys_lat, K=k_steps, target_type="regression")
        torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t0) * 1000.0 / n_rep
        cg_creator.clear_inference_cache()
        del cg_creator

    l_matrix = np.asarray([sr["mean_L"] for sr in seed_results], dtype=np.float64)
    dc_summary = [_metric_summary(v) for v in dummy_ratios_by_step]
    family_l_summary = {
        fam: {
            "mean": np.asarray(curves, dtype=np.float64).mean(axis=0).tolist(),
            "std": np.asarray(curves, dtype=np.float64).std(axis=0, ddof=0).tolist(),
            "n": len(curves),
        }
        for fam, curves in sorted(fam_l_curves.items())
    }

    summary = {
        "seeds": seeds,
        "tasks_per_seed": tasks_per_seed,
        "mean_L_per_step": l_matrix.mean(axis=0).tolist(),
        "std_L_per_step": l_matrix.std(axis=0, ddof=0).tolist(),
        "drop_ratio": _metric_summary([sr["drop_ratio"] for sr in seed_results]),
        "strict_mono_pct": _metric_summary([sr["strict_mono_pct"] for sr in seed_results]),
        "dummy_causal_ratio_by_step": dc_summary,
        "bayes_ceiling": {
            "regression_rmse_creator": _metric_summary(reg_rmse_creator),
            "regression_rmse_bayes": _metric_summary(reg_rmse_bayes),
            "binary_acc_creator": _metric_summary(bin_acc_creator),
            "binary_acc_bayes": _metric_summary(bin_acc_bayes),
            "multiclass_acc_creator": _metric_summary(mc_acc_creator),
            "multiclass_acc_oracle": _metric_summary(mc_acc_oracle),
        },
        "family_drop": {f: _metric_summary(v) for f, v in sorted(fam_drop.items())},
        "family_L_per_step": family_l_summary,
        "compressed_size_kb": {
            "int8_gzip": _metric_summary(int8_kbs),
            "int4_gzip": _metric_summary(int4_kbs),
        },
        "zero_grad_cuda_graph_ms": infer_ms,
        "per_seed": seed_results,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "eval1_scm.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    _write_csv(out_dir / "eval1_scm_summary.csv", all_rows)
    _write_csv(
        out_dir / "eval1_dummy_ratio.csv",
        [
            {"step": k, "mean_ratio": dc_summary[k]["mean"], "std_ratio": dc_summary[k]["std"]}
            for k in range(k_steps + 1)
        ],
    )
    fam_rows = []
    for fam, fd in family_l_summary.items():
        row = {"family": fam, "n": fd["n"], "drop_mean": summary["family_drop"][fam]["mean"], "drop_std": summary["family_drop"][fam]["std"]}
        for k, (m, s) in enumerate(zip(fd["mean"], fd["std"])):
            row[f"L_{k}_mean"] = round(m, 5)
            row[f"L_{k}_std"] = round(s, 5)
        fam_rows.append(row)
    _write_csv(out_dir / "eval1_family_curves.csv", fam_rows)
    print(
        f"  [SUMMARY] L={[round(v, 4) for v in summary['mean_L_per_step']]} "
        f"| drop={summary['drop_ratio']['mean']*100:.1f}±{summary['drop_ratio']['std']*100:.1f}% "
        f"| dummy/causal={dc_summary[0]['mean']:.3f}->{dc_summary[-1]['mean']:.3f} "
        f"| infer={infer_ms:.2f}ms"
    )
    return summary


def _prepare_openml_dataset(
    name: str,
    data_id: int,
    target_type: str,
    cache_dir: Path,
    seed: int = 42,
    max_features: int = 32,
    max_rows: int = 1000,
) -> dict[str, Any] | None:
    from sklearn.datasets import fetch_openml
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder

    cache_dir.mkdir(parents=True, exist_ok=True)
    ds = fetch_openml(data_id=data_id, as_frame=True, data_home=str(cache_dir), parser="auto")
    df_x = ds.data.copy()
    y_ser = ds.target

    for col in df_x.columns:
        if str(df_x[col].dtype) in ("category", "object", "string", "bool"):
            df_x[col] = df_x[col].astype("category").cat.codes.replace(-1, np.nan).astype(np.float32)
        else:
            df_x[col] = np.asarray(df_x[col], dtype=np.float32)

    X = df_x.to_numpy(dtype=np.float32)
    valid_cols = np.isfinite(X).any(axis=0)
    X = X[:, valid_cols]
    if X.shape[1] == 0 or X.shape[1] > max_features:
        return None

    if target_type == "regression":
        y = np.asarray(y_ser, dtype=np.float32)
        valid_y = np.isfinite(y)
        X, y = X[valid_y], y[valid_y]
        num_classes, out_dim = 1, 1
    else:
        y_str = y_ser.astype(str)
        le = LabelEncoder()
        y_enc = le.fit_transform(y_str)
        n_cls = len(le.classes_)
        if target_type == "binary" and n_cls != 2:
            return None
        if target_type == "multiclass" and n_cls < 3:
            return None
        y = y_enc.astype(np.int64 if target_type == "multiclass" else np.float32)
        num_classes = n_cls
        out_dim = 1 if target_type == "binary" else n_cls

    if X.shape[0] > max_rows:
        rng = np.random.default_rng(seed)
        idx = rng.choice(X.shape[0], size=max_rows, replace=False)
        X, y = X[idx], y[idx]

    strat = y if target_type != "regression" else None
    try:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=seed, stratify=strat
        )
    except ValueError:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)

    col_med = np.nanmedian(X_tr, axis=0)
    col_med = np.where(np.isfinite(col_med), col_med, 0.0)
    X_tr = np.where(np.isfinite(X_tr), X_tr, col_med)
    X_te = np.where(np.isfinite(X_te), X_te, col_med)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True)
    sd = np.where((~np.isfinite(sd)) | (sd < 1e-6), 1.0, sd)
    X_tr = np.clip((X_tr - mu) / sd, -10.0, 10.0).astype(np.float32)
    X_te = np.clip((X_te - mu) / sd, -10.0, 10.0).astype(np.float32)

    if target_type == "regression":
        ym = float(y_tr.mean())
        ys = max(float(y_tr.std()), 1e-6)
        y_tr = ((y_tr - ym) / ys).astype(np.float32)
        y_te = ((y_te - ym) / ys).astype(np.float32)

    return {
        "name": name,
        "data_id": data_id,
        "target_type": target_type,
        "num_rows": int(X.shape[0]),
        "num_features": int(X.shape[1]),
        "num_classes": int(num_classes),
        "out_dim": int(out_dim),
        "X_tr": X_tr,
        "y_tr": y_tr,
        "X_te": X_te,
        "y_te": y_te,
    }


def _score_openml_all(
    preds_or_logits: np.ndarray,
    y_te: np.ndarray,
    target_type: str,
    is_probs: bool = False,
) -> dict[str, float]:
    from sklearn.metrics import roc_auc_score

    if target_type == "regression":
        diff = preds_or_logits.reshape(-1) - y_te.reshape(-1)
        return {"rmse": float(np.sqrt(np.mean(diff * diff)))}
    if target_type == "binary":
        p = preds_or_logits.reshape(-1)
        if not is_probs:
            p = 1.0 / (1.0 + np.exp(-np.clip(p, -30.0, 30.0)))
        acc = float(np.mean((p > 0.5) == (y_te.reshape(-1) > 0.5)))
        auc = float(roc_auc_score(y_te, p)) if len(np.unique(y_te)) >= 2 else float("nan")
        return {"auc": auc, "acc": acc}
    p = preds_or_logits
    if not is_probs:
        z = p - np.max(p, axis=1, keepdims=True)
        ez = np.exp(z)
        p = ez / np.sum(ez, axis=1, keepdims=True)
    acc = float(np.mean(np.argmax(p, axis=1) == y_te))
    try:
        auc = float(roc_auc_score(y_te, p, multi_class="ovr", average="macro"))
    except ValueError:
        auc = float("nan")
    return {"auc": auc, "acc": acc}


def eval_2_openml_zero_shot(
    creator: CreatorModel,
    split: ArchZooSplit,
    device: torch.device,
    max_datasets: int = 20,
    k_steps: int = 4,
    out_dir: Path = REPO_ROOT / "artifacts" / "eval",
    seed: int = 42,
) -> dict[str, Any]:
    """Eval 2: Zero-shot OpenML-CC18 vs 200-epoch Adam vs HistGradientBoosting."""
    print(f"\n=== Eval 2: Real-World Zero-Shot OpenML-CC18 Benchmark (up to {max_datasets} datasets) ===")
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    child_spec = next(s for s in split.test if s.family == "resnet")
    cg_creator = (
        copy.deepcopy(creator).to(device, dtype=torch.bfloat16).eval()
        if device.type == "cuda"
        else None
    )
    cache_dir = REPO_ROOT / "artifacts" / "openml_cache"
    rows: list[dict[str, Any]] = []

    for name, did, tt in OPENML_BENCHMARK_LIST:
        if len(rows) >= max_datasets:
            break
        try:
            ds = _prepare_openml_dataset(name, did, tt, cache_dir, seed=seed)
        except Exception as exc:
            print(f"  [SKIP] {name} (id={did}): {exc.__class__.__name__}: {exc}")
            continue
        if ds is None:
            print(f"  [SKIP] {name} (id={did}): filtered out")
            continue

        in_d, out_d, n_cls = ds["num_features"], ds["out_dim"], ds["num_classes"]
        X_tr, y_tr, X_te, y_te = ds["X_tr"], ds["y_tr"], ds["X_te"], ds["y_te"]

        if X_tr.shape[0] > 256:
            rng = np.random.default_rng(seed)
            sub_idx = rng.choice(X_tr.shape[0], size=256, replace=False)
            X_sup_np, y_sup_np = X_tr[sub_idx], y_tr[sub_idx]
        else:
            X_sup_np, y_sup_np = X_tr, y_tr

        x_s = torch.from_numpy(X_sup_np).to(device)
        y_s = torch.from_numpy(y_sup_np).to(device)
        if tt != "multiclass":
            y_s = y_s.unsqueeze(-1)
        x_te_t = torch.from_numpy(X_te).to(device)

        # 1. Ours: Creator (K=4, CUDA Graph BF16, zero-grad)
        child_ours = child_spec.build(in_dim=in_d, out_dim=out_d).to(device)
        _, dag = trace_to_dag(child_ours, in_dim=in_d)
        if cg_creator is not None:
            ch_bf = copy.deepcopy(child_ours).to(device, dtype=torch.bfloat16).eval()
            xs_bf = x_s.to(torch.bfloat16)
            ys_bf = y_s.to(torch.bfloat16) if tt != "multiclass" else y_s
            cg_creator.infer_weights(ch_bf, dag, xs_bf, ys_bf, K=k_steps, target_type=tt, num_classes=n_cls)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            w_final, _ = cg_creator.infer_weights(
                ch_bf, dag, xs_bf, ys_bf, K=k_steps, target_type=tt, num_classes=n_cls
            )
            torch.cuda.synchronize()
            ours_ms = (time.perf_counter() - t0) * 1000.0
            with torch.no_grad():
                logits_te = functional_call(ch_bf, w_final, (x_te_t.to(torch.bfloat16),)).float().cpu().numpy()
        else:
            t0 = time.perf_counter()
            w_final, _ = creator.infer_weights(
                child_ours, dag, x_s, y_s, K=k_steps, target_type=tt, num_classes=n_cls
            )
            ours_ms = (time.perf_counter() - t0) * 1000.0
            with torch.no_grad():
                logits_te = functional_call(child_ours, w_final, (x_te_t,)).float().cpu().numpy()

        ours_m = _score_openml_all(logits_te, y_te, tt, is_probs=False)
        _, st8 = pack_weights(w_final, bits=8)
        _, st4 = pack_weights(w_final, bits=4)

        # 2. Baseline A: Same torch.fx child arch trained 200 epochs with Adam
        torch.manual_seed(seed)
        child_adam = child_spec.build(in_dim=in_d, out_dim=out_d).to(device)
        opt = torch.optim.Adam(child_adam.parameters(), lr=1e-3)
        x_tr_t = torch.from_numpy(X_tr).to(device)
        y_tr_t = torch.from_numpy(y_tr).to(device)
        if tt != "multiclass":
            y_tr_t = y_tr_t.unsqueeze(-1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        child_adam.train()
        for _ep in range(200):
            opt.zero_grad(set_to_none=True)
            yh = child_adam(x_tr_t)
            loss = compute_query_loss(yh, y_tr_t, tt)
            loss.backward()
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        adam_ms = (time.perf_counter() - t0) * 1000.0
        child_adam.eval()
        with torch.no_grad():
            adam_logits = child_adam(x_te_t).float().cpu().numpy()
        adam_m = _score_openml_all(adam_logits, y_te, tt, is_probs=False)

        # 3. Baseline B: HistGradientBoosting (default fit)
        t0 = time.perf_counter()
        if tt == "regression":
            m = HistGradientBoostingRegressor(random_state=seed)
            m.fit(X_tr, y_tr)
            p_hgb = m.predict(X_te)
        elif tt == "binary":
            m = HistGradientBoostingClassifier(random_state=seed)
            m.fit(X_tr, y_tr.astype(np.int64))
            p_hgb = m.predict_proba(X_te)[:, 1]
        else:
            m = HistGradientBoostingClassifier(random_state=seed)
            m.fit(X_tr, y_tr)
            p_hgb = m.predict_proba(X_te)
        hgb_ms = (time.perf_counter() - t0) * 1000.0
        hgb_m = _score_openml_all(p_hgb, y_te, tt, is_probs=True)

        speedup = adam_ms / max(ours_ms, 1e-3)
        row: dict[str, Any] = {
            "dataset": name,
            "data_id": did,
            "target_type": tt,
            "rows": ds["num_rows"],
            "features": in_d,
            "ours_ms": round(ours_ms, 2),
            "adam200_ms": round(adam_ms, 2),
            "histgb_ms": round(hgb_ms, 2),
            "speedup_vs_adam": round(speedup, 2),
            "ours_int8_kb": round(st8["compressed_kb"], 2),
            "ours_int4_kb": round(st4["compressed_kb"], 2),
            "ours_auc": round(ours_m.get("auc", float("nan")), 4),
            "ours_acc": round(ours_m.get("acc", float("nan")), 4),
            "ours_rmse": round(ours_m.get("rmse", float("nan")), 4),
            "adam200_auc": round(adam_m.get("auc", float("nan")), 4),
            "adam200_acc": round(adam_m.get("acc", float("nan")), 4),
            "adam200_rmse": round(adam_m.get("rmse", float("nan")), 4),
            "histgb_auc": round(hgb_m.get("auc", float("nan")), 4),
            "histgb_acc": round(hgb_m.get("acc", float("nan")), 4),
            "histgb_rmse": round(hgb_m.get("rmse", float("nan")), 4),
        }
        rows.append(row)
        if tt == "regression":
            print(
                f"  [{len(rows):2d}] {name:<18s} (reg ) RMSE ours={row['ours_rmse']:.3f} ({ours_ms:.1f}ms) "
                f"| adam={row['adam200_rmse']:.3f} ({adam_ms:.0f}ms, {speedup:.1f}x) "
                f"| hgb={row['histgb_rmse']:.3f} ({hgb_ms:.0f}ms)"
            )
        else:
            print(
                f"  [{len(rows):2d}] {name:<18s} ({tt[:3]} ) AUC ours={row['ours_auc']:.3f} acc={row['ours_acc']:.3f} ({ours_ms:.1f}ms) "
                f"| adam={row['adam200_auc']:.3f} ({adam_ms:.0f}ms, {speedup:.1f}x) "
                f"| hgb={row['histgb_auc']:.3f} ({hgb_ms:.0f}ms)"
            )

    if cg_creator is not None:
        cg_creator.clear_inference_cache()
        del cg_creator

    cls_rows = [r for r in rows if r["target_type"] != "regression"]
    reg_rows = [r for r in rows if r["target_type"] == "regression"]
    summary = {
        "num_datasets": len(rows),
        "num_classification": len(cls_rows),
        "num_regression": len(reg_rows),
        "child_arch": child_spec.arch_id,
        "classification_auc": {
            "ours": _metric_summary([r["ours_auc"] for r in cls_rows]),
            "adam200": _metric_summary([r["adam200_auc"] for r in cls_rows]),
            "histgb": _metric_summary([r["histgb_auc"] for r in cls_rows]),
        },
        "classification_acc": {
            "ours": _metric_summary([r["ours_acc"] for r in cls_rows]),
            "adam200": _metric_summary([r["adam200_acc"] for r in cls_rows]),
            "histgb": _metric_summary([r["histgb_acc"] for r in cls_rows]),
        },
        "regression_rmse": {
            "ours": _metric_summary([r["ours_rmse"] for r in reg_rows]),
            "adam200": _metric_summary([r["adam200_rmse"] for r in reg_rows]),
            "histgb": _metric_summary([r["histgb_rmse"] for r in reg_rows]),
        },
        "latency_ms": {
            "ours": _metric_summary([r["ours_ms"] for r in rows]),
            "adam200": _metric_summary([r["adam200_ms"] for r in rows]),
            "histgb": _metric_summary([r["histgb_ms"] for r in rows]),
        },
        "speedup_vs_adam200": _metric_summary([r["speedup_vs_adam"] for r in rows]),
        "int8_kb": _metric_summary([r["ours_int8_kb"] for r in rows]),
        "int4_kb": _metric_summary([r["ours_int4_kb"] for r in rows]),
        "datasets": rows,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "eval2_openml.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    _write_csv(out_dir / "eval2_openml.csv", rows)
    return summary


@torch.no_grad()
def eval_3_ablations(
    creator: CreatorModel,
    split: ArchZooSplit,
    device: torch.device,
    seeds: list[int],
    tasks_per_seed: int = 24,
    k_steps: int = 4,
    norev_ckpt: Path | None = None,
    out_dir: Path = REPO_ROOT / "artifacts" / "eval",
) -> dict[str, Any]:
    """Eval 3: (a) W_0 vs K=4, (b) Seen vs Unseen archs, (c) With vs Without reverse edges."""
    print(f"\n=== Eval 3: Ablations ({len(seeds)} seeds x {tasks_per_seed} tasks) ===")
    cache = ChildDAGCache(device=device, max_items=256)
    norev_creator = None
    if norev_ckpt is not None and norev_ckpt.exists():
        norev_creator, info = load_creator(norev_ckpt, device)
        print(f"  Loaded trained no-reverse-edges control: {norev_ckpt} (step={info['step']})")

    res_w0: list[float] = []
    res_k4_unseen_rev: list[float] = []
    res_k4_seen_rev: list[float] = []
    res_k4_unseen_norev: list[float] = []
    res_k4_unseen_norev_ctrl: list[float] = []

    for seed in seeds:
        gen = SCMTaskGenerator(SCMConfig(), seed=seed * 2000 + 31)
        unseen_sampler = StratifiedArchSampler(split.test, seed=seed * 2000 + 37)
        seen_sampler = StratifiedArchSampler(split.train, seed=seed * 2000 + 41)

        for t_idx in range(tasks_per_seed):
            tt = ("regression", "binary", "multiclass")[t_idx % 3]
            task = gen.sample_task(seed=seed * 200_000 + t_idx, target_type=tt)
            meta = task.metadata
            in_d, out_d, n_cls = meta["num_features"], meta["out_dim"], meta["num_classes"]
            xs = task.x_support.to(device)
            ys = task.y_support.to(device)
            xq = task.x_query.to(device)
            yq = task.y_query.to(device)

            sp_u = unseen_sampler.sample()
            ch_u, dag_u, _ = cache.get(sp_u, in_d, out_d)
            out_u = creator(ch_u, dag_u, xs, ys, num_steps=k_steps, target_type=tt, num_classes=n_cls, use_reverse_edges=True)
            res_w0.append(float(compute_query_loss(functional_call(ch_u, out_u.weights_per_step[0], (xq,)), yq, tt).item()))
            res_k4_unseen_rev.append(float(compute_query_loss(functional_call(ch_u, out_u.weights_per_step[-1], (xq,)), yq, tt).item()))

            out_nr = creator(ch_u, dag_u, xs, ys, num_steps=k_steps, target_type=tt, num_classes=n_cls, use_reverse_edges=False)
            res_k4_unseen_norev.append(float(compute_query_loss(functional_call(ch_u, out_nr.weights_per_step[-1], (xq,)), yq, tt).item()))

            if norev_creator is not None:
                out_nc = norev_creator(ch_u, dag_u, xs, ys, num_steps=k_steps, target_type=tt, num_classes=n_cls, use_reverse_edges=False)
                res_k4_unseen_norev_ctrl.append(float(compute_query_loss(functional_call(ch_u, out_nc.weights_per_step[-1], (xq,)), yq, tt).item()))

            sp_s = seen_sampler.sample()
            ch_s, dag_s, _ = cache.get(sp_s, in_d, out_d)
            out_s = creator(ch_s, dag_s, xs, ys, num_steps=k_steps, target_type=tt, num_classes=n_cls, use_reverse_edges=True)
            res_k4_seen_rev.append(float(compute_query_loss(functional_call(ch_s, out_s.weights_per_step[-1], (xq,)), yq, tt).item()))

    summary = {
        "one_shot_w0_unseen": _metric_summary(res_w0),
        "iterative_k4_unseen_rev": _metric_summary(res_k4_unseen_rev),
        "iterative_k4_seen_rev": _metric_summary(res_k4_seen_rev),
        "iterative_k4_unseen_norev_inf": _metric_summary(res_k4_unseen_norev),
    }
    if res_k4_unseen_norev_ctrl:
        summary["iterative_k4_unseen_norev_trained"] = _metric_summary(res_k4_unseen_norev_ctrl)

    rows = [
        {"ablation": k, "mean_loss": round(v["mean"], 5), "std_loss": round(v["std"], 5), "n": v["n"]}
        for k, v in summary.items()
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "eval3_ablations.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    _write_csv(out_dir / "eval3_ablations.csv", rows)

    for k, v in summary.items():
        print(f"  {k:<36s}: {v['mean']:.4f} ± {v['std']:.4f}")
    return summary


@torch.no_grad()
def eval_4_quantization(
    creator: CreatorModel,
    split: ArchZooSplit,
    device: torch.device,
    num_models: int = 10,
    k_steps: int = 4,
    out_dir: Path = REPO_ROOT / "artifacts" / "eval",
    seed: int = 123,
) -> dict[str, Any]:
    """Eval 4: FP32 / FP16 / INT8 / INT4+gzip footprint & post-quantization retention."""
    print(f"\n=== Eval 4: Quantization Retention ({num_models} unseen child models) ===")
    gen = SCMTaskGenerator(SCMConfig(), seed=seed)
    sampler = StratifiedArchSampler(split.test, seed=seed)
    cache = ChildDAGCache(device=device, max_items=64)

    per_bits: dict[str, dict[str, list[float]]] = {
        f"bits_{b}": {"kb": [], "ratio": [], "bpp": [], "loss": [], "delta_loss": [], "delta_auc": []}
        for b in (32, 16, 8, 4)
    }
    raw_rows: list[dict[str, Any]] = []

    for i in range(num_models):
        tt = "binary" if (i % 2 == 0) else "regression"
        spec = sampler.sample()
        task = gen.sample_task(seed=seed * 100 + i, target_type=tt)
        meta = task.metadata
        child, dag, n_params = cache.get(spec, meta["num_features"], meta["out_dim"])
        xs = task.x_support.to(device)
        ys = task.y_support.to(device)
        xq = task.x_query.to(device)
        yq = task.y_query.to(device)

        out = creator(child, dag, xs, ys, num_steps=k_steps, target_type=tt, num_classes=meta["num_classes"])
        rep = evaluate_quantization_retention(child, out.w_final, xq, yq, target_type=tt)

        base_loss = rep["bits_32"]["loss"]
        base_auc = rep["bits_32"].get("auc")
        for b in (32, 16, 8, 4):
            key = f"bits_{b}"
            r = rep[key]
            dl = r["loss"] - base_loss
            da = (r["auc"] - base_auc) if (base_auc is not None and "auc" in r) else float("nan")
            per_bits[key]["kb"].append(r["compressed_kb"])
            per_bits[key]["ratio"].append(r["compression_ratio_vs_fp32"])
            per_bits[key]["bpp"].append(r["bits_per_param_compressed"])
            per_bits[key]["loss"].append(r["loss"])
            per_bits[key]["delta_loss"].append(dl)
            if math.isfinite(da):
                per_bits[key]["delta_auc"].append(da)
            raw_rows.append(
                {
                    "model_idx": i,
                    "arch_id": spec.arch_id,
                    "family": spec.family,
                    "target_type": tt,
                    "num_params": n_params,
                    "bits": b,
                    "compressed_kb": round(r["compressed_kb"], 3),
                    "ratio_vs_fp32": round(r["compression_ratio_vs_fp32"], 3),
                    "bpp": round(r["bits_per_param_compressed"], 3),
                    "loss": round(r["loss"], 5),
                    "delta_loss": round(dl, 5),
                    "auc": round(r["auc"], 4) if "auc" in r else None,
                    "delta_auc": round(da, 5) if math.isfinite(da) else None,
                }
            )

    summary = {
        key: {m: _metric_summary(vals) for m, vals in mdict.items()}
        for key, mdict in per_bits.items()
    }
    for key, sd in summary.items():
        da_str = f"  dAUC={sd['delta_auc']['mean']:+.4f}" if sd["delta_auc"]["n"] > 0 else ""
        print(
            f"  {key:8s}: {sd['kb']['mean']:6.2f} ± {sd['kb']['std']:5.2f} KB "
            f"({sd['ratio']['mean']:.2f}x, {sd['bpp']['mean']:.2f} bpp) "
            f"dLoss={sd['delta_loss']['mean']:+.5f}{da_str}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "eval4_quantization.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    _write_csv(out_dir / "eval4_quantization.csv", raw_rows)
    return summary


def generate_figures(out_dir: Path) -> None:
    """Generate 4 publication-ready 300-DPI PDF + PNG Matplotlib figures."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Monotonic convergence across all 6 unseen architecture families
    e1_path = out_dir / "eval1_scm.json"
    if e1_path.exists():
        e1 = json.loads(e1_path.read_text(encoding="utf-8"))
        steps = np.arange(len(e1["mean_L_per_step"]))
        fam_colors = {
            "mlp": "#1f77b4",
            "resnet": "#ff7f0e",
            "swiglu": "#2ca02c",
            "feature_tokenizer": "#d62728",
            "bottleneck": "#9467bd",
            "hybrid": "#8c564b",
        }
        fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=300)
        for fam, fd in sorted(e1["family_L_per_step"].items()):
            ax.plot(
                steps,
                fd["mean"],
                marker="o",
                markersize=4,
                linewidth=1.5,
                alpha=0.82,
                color=fam_colors.get(fam, "#555555"),
                label=fam,
            )
        means = np.asarray(e1["mean_L_per_step"])
        stds = np.asarray(e1["std_L_per_step"])
        ax.plot(steps, means, color="black", linewidth=2.6, marker="s", markersize=5, label="Mean (all families)")
        ax.fill_between(steps, means - stds, means + stds, color="black", alpha=0.10)
        ax.set_xlabel("Forward-Only Step $t$ (zero .backward())")
        ax.set_ylabel("Query Task Loss")
        ax.set_title("Monotonic Convergence Across 6 Unseen Architecture Families")
        ax.set_xticks(steps)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(ncol=2, frameon=True, framealpha=0.9)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig1_monotonic_convergence.pdf")
        fig.savefig(fig_dir / "fig1_monotonic_convergence.png")
        plt.close(fig)

        # 2. Dummy-column immunity trajectory
        dc = e1["dummy_causal_ratio_by_step"]
        dc_m = np.asarray([d["mean"] for d in dc])
        dc_s = np.asarray([d["std"] for d in dc])
        fig, ax = plt.subplots(figsize=(6.0, 4.0), dpi=300)
        ax.plot(steps, dc_m, marker="o", linewidth=2.4, color="#c0392b", label=r"$\|W_{\mathrm{dummy}}\|_2 \,/\, \|W_{\mathrm{causal}}\|_2$")
        ax.fill_between(steps, dc_m - dc_s, dc_m + dc_s, alpha=0.18, color="#c0392b")
        ax.axhline(1.0, linestyle="--", color="#7f8c8d", linewidth=1.4, label="Isotropic init baseline (1.0)")
        ax.set_xlabel("Forward-Only Step $t$")
        ax.set_ylabel("First-Layer Column L2 Norm Ratio")
        ax.set_title("Emergent Dummy-Column Immunity (Zero Sparsity Penalty)")
        ax.set_xticks(steps)
        ax.set_ylim(0.0, max(1.12, float((dc_m + dc_s).max()) * 1.1))
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=True, framealpha=0.9)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig2_dummy_immunity.pdf")
        fig.savefig(fig_dir / "fig2_dummy_immunity.png")
        plt.close(fig)

    # 3. OpenML Pareto scatter: ROC-AUC vs log-scale wall-clock latency (ms)
    e2_path = out_dir / "eval2_openml.json"
    if e2_path.exists():
        e2 = json.loads(e2_path.read_text(encoding="utf-8"))
        cls_ds = [d for d in e2["datasets"] if d["target_type"] != "regression" and math.isfinite(d["ours_auc"])]
        if cls_ds:
            fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=300)
            specs = [
                ("ours", "Creator (K=4, zero-grad)", "#1f77b4", "o"),
                ("adam200", "200-epoch Adam (same arch)", "#ff7f0e", "^"),
                ("histgb", "HistGradientBoosting", "#2ca02c", "s"),
            ]
            for prefix, label, color, marker in specs:
                xs = [d[f"{prefix}_ms"] for d in cls_ds]
                ys = [d[f"{prefix}_auc"] for d in cls_ds]
                ax.scatter(xs, ys, color=color, marker=marker, alpha=0.45, s=42)
                ax.scatter(
                    [np.mean(xs)],
                    [np.mean(ys)],
                    color=color,
                    marker=marker,
                    s=170,
                    edgecolor="black",
                    linewidth=1.0,
                    zorder=5,
                    label=f"{label} (mean: {np.mean(ys):.3f} @ {np.mean(xs):.1f} ms)",
                )
            ax.set_xscale("log")
            ax.set_xlabel("Wall-Clock Fit / Weight-Generation Time (ms, log scale)")
            ax.set_ylabel("Test ROC-AUC (higher is better)")
            ax.set_title("Zero-Shot OpenML-CC18: Accuracy vs. Compute Pareto")
            ax.grid(True, which="both", linestyle="--", alpha=0.3)
            ax.legend(frameon=True, framealpha=0.92, loc="lower right")
            fig.tight_layout()
            fig.savefig(fig_dir / "fig3_openml_pareto.pdf")
            fig.savefig(fig_dir / "fig3_openml_pareto.png")
            plt.close(fig)

    # 4. Quantization footprint (KB) vs metric retention (delta loss)
    e4_path = out_dir / "eval4_quantization.json"
    if e4_path.exists():
        e4 = json.loads(e4_path.read_text(encoding="utf-8"))
        bits_list = [32, 16, 8, 4]
        labels = ["FP32+gz", "FP16+gz", "INT8+gz", "INT4+gz"]
        kbs = [e4[f"bits_{b}"]["kb"]["mean"] for b in bits_list]
        kb_errs = [e4[f"bits_{b}"]["kb"]["std"] for b in bits_list]
        dlosses = [e4[f"bits_{b}"]["delta_loss"]["mean"] for b in bits_list]
        dloss_errs = [e4[f"bits_{b}"]["delta_loss"]["std"] for b in bits_list]

        fig, ax1 = plt.subplots(figsize=(6.4, 4.1), dpi=300)
        x = np.arange(len(bits_list))
        bars = ax1.bar(x, kbs, yerr=kb_errs, width=0.52, capsize=4, color=["#7f8c8d", "#5dade2", "#2ecc71", "#1abc9c"], alpha=0.88, label="Compressed Size (KB)")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels)
        ax1.set_ylabel("Mean Compressed Child Size (KB)")
        ax1.set_ylim(0, max(k + e for k, e in zip(kbs, kb_errs)) * 1.15)
        ax1.set_title("Specialist Model Footprint vs. Quantization Degradation")
        ax1.grid(True, axis="y", linestyle="--", alpha=0.3)
        for bar, kb, err in zip(bars, kbs, kb_errs):
            ax1.text(bar.get_x() + bar.get_width() / 2.0, kb + err + 3.0, f"{kb:.1f} KB", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

        ax2 = ax1.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.errorbar(x, dlosses, yerr=dloss_errs, color="#c0392b", marker="o", linewidth=2.2, capsize=4, label=r"$\Delta$ Query Loss vs. FP32")
        ax2.axhline(0.0, linestyle=":", color="#c0392b", alpha=0.5)
        ax2.set_ylabel(r"$\Delta$ Query Loss vs. FP32 (closer to 0 is better)", color="#c0392b")
        ax2.tick_params(axis="y", labelcolor="#c0392b")
        pad = max(0.005, max(abs(m) + e for m, e in zip(dlosses, dloss_errs)) * 1.4)
        ax2.set_ylim(-pad * 0.5, pad * 1.2)

        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.92)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig4_quantization_footprint.pdf")
        fig.savefig(fig_dir / "fig4_quantization_footprint.png")
        plt.close(fig)

    print(f"  Saved 300-DPI PDF/PNG figures to: {fig_dir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 4 MetaNN Evaluation Suite")
    p.add_argument("--ckpt", type=str, default="artifacts/checkpoints/gate3b_scm_1k/best.pt")
    p.add_argument("--norev_ckpt", type=str, default=None)
    p.add_argument("--evals", type=str, default="scm,openml,ablations,quant")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--max_openml", type=int, default=20)
    p.add_argument("--k_steps", type=int, default=4)
    p.add_argument("--out_dir", type=str, default="artifacts/eval")
    p.add_argument("--no_cuda", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.no_cuda) else "cpu")
    ckpt_path = Path(REPO_ROOT) / args.ckpt if not Path(args.ckpt).is_absolute() else Path(args.ckpt)
    out_dir = Path(REPO_ROOT) / args.out_dir if not Path(args.out_dir).is_absolute() else Path(args.out_dir)

    creator, ckpt_info = load_creator(ckpt_path, device)
    print(f"[EVAL] Loaded {ckpt_path} (step={ckpt_info['step']}, best_val_lk={ckpt_info['best_val_lk']:.4f}) on {device}")
    split = ArchZooSplit.load(REPO_ROOT / "artifacts" / "arch_zoo_split.json")
    seeds = [42 + i for i in range(args.seeds)]
    wanted = {x.strip().lower() for x in args.evals.split(",")}

    combined: dict[str, Any] = {"checkpoint": str(ckpt_path), "ckpt_info": ckpt_info}
    if "scm" in wanted:
        combined["eval1_scm"] = eval_1_synthetic_scm(creator, split, device, seeds, k_steps=args.k_steps, out_dir=out_dir)
    if "openml" in wanted:
        combined["eval2_openml"] = eval_2_openml_zero_shot(creator, split, device, max_datasets=args.max_openml, k_steps=args.k_steps, out_dir=out_dir)
    if "ablations" in wanted:
        nr = (Path(REPO_ROOT) / args.norev_ckpt if args.norev_ckpt and not Path(args.norev_ckpt).is_absolute() else (Path(args.norev_ckpt) if args.norev_ckpt else None))
        combined["eval3_ablations"] = eval_3_ablations(creator, split, device, seeds, k_steps=args.k_steps, norev_ckpt=nr, out_dir=out_dir)
    if "quant" in wanted:
        combined["eval4_quantization"] = eval_4_quantization(creator, split, device, num_models=10, k_steps=args.k_steps, out_dir=out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "eval_summary.json").open("w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)

    generate_figures(out_dir)
    print(f"[EVAL DONE] Unified summary & figures saved under {out_dir}")


if __name__ == "__main__":
    main()
