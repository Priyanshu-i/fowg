"""Zero-retraining scalability analysis & 3-panel publication figure (fig5_scalability).

Reads existing verified artifacts:
  - ``artifacts/eval/eval1_scm_summary.csv`` (150 unseen arch-task pairs across 5 seeds)
  - ``artifacts/arch_zoo_split.json`` (exact child parameter counts & block depth)
  - ``artifacts/logs/gate3b_scm_1k.csv`` + ``.jsonl`` (validation L_4 across steps 100..1000)

Outputs:
  - ``artifacts/eval/eval5_scalability.json``
  - ``artifacts/eval/eval5_scalability.csv``
  - ``artifacts/eval/fig5_scalability.pdf`` (300 DPI, figsize=(12, 3.4))
  - ``artifacts/eval/fig5_scalability.png`` (300 DPI, figsize=(12, 3.4))
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.arch.fx_graph import trace_to_dag
from src.arch.zoo_generator import ArchZooSplit


PARAM_BUCKETS: list[tuple[str, int, int]] = [
    ("5K-15K", 0, 15_000),
    ("15K-35K", 15_000, 35_000),
    ("35K-65K", 35_000, 65_000),
    ("65K-100K", 65_000, 105_000),
]


def _bucket_label(num_params: int) -> str:
    for label, lo, hi in PARAM_BUCKETS:
        if lo <= num_params < hi:
            return label
    return PARAM_BUCKETS[-1][0]


def _stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0)), "n": int(arr.size)}


def run_scalability_analysis() -> dict[str, Any]:
    eval_dir = REPO_ROOT / "artifacts" / "eval"
    eval1_csv = eval_dir / "eval1_scm_summary.csv"
    zoo_path = REPO_ROOT / "artifacts" / "arch_zoo_split.json"
    log_csv = REPO_ROOT / "artifacts" / "logs" / "gate3b_scm_1k.csv"
    log_jsonl = REPO_ROOT / "artifacts" / "logs" / "gate3b_scm_1k.jsonl"

    # 1. Load unseen test architecture specs and compute exact FX DAG node/edge counts
    split = ArchZooSplit.load(zoo_path)
    arch_meta: dict[str, dict[str, Any]] = {}
    for spec in split.test:
        mod = spec.build()
        _, dag = trace_to_dag(mod, in_dim=spec.default_in_dim)
        arch_meta[spec.arch_id] = {
            "num_params": int(spec.num_params),
            "family": spec.family,
            "num_blocks": len(spec.blocks),
            "dag_nodes": int(dag.num_nodes),
            "dag_edges": int(dag.num_edges),
        }

    # 2. Join Eval 1 unseen results with param counts and FX DAG complexity
    joined_rows: list[dict[str, Any]] = []
    with eval1_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            aid = row["arch_id"]
            am = arch_meta[aid]
            drop_pct = float(row["drop_ratio"]) * 100.0
            joined_rows.append(
                {
                    "seed": int(row["seed"]),
                    "task_idx": int(row["task_idx"]),
                    "family": row["family"],
                    "arch_id": aid,
                    "target_type": row["target_type"],
                    "num_params": am["num_params"],
                    "param_bucket": _bucket_label(am["num_params"]),
                    "num_blocks": am["num_blocks"],
                    "dag_nodes": am["dag_nodes"],
                    "dag_edges": am["dag_edges"],
                    "L_0": float(row["L_0"]),
                    "L_4": float(row["L_4"]),
                    "drop_ratio": float(row["drop_ratio"]),
                    "drop_pct": round(drop_pct, 4),
                    "strict_mono": int(row["strict_mono"]),
                }
            )

    # Save enriched CSV
    out_csv = eval_dir / "eval5_scalability.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(joined_rows[0].keys()))
        writer.writeheader()
        writer.writerows(joined_rows)

    # ---- Panel A: Child Parameter Scaling ----
    params_arr = np.asarray([r["num_params"] for r in joined_rows], dtype=np.float64)
    drops_arr = np.asarray([r["drop_pct"] for r in joined_rows], dtype=np.float64)
    l4_arr = np.asarray([r["L_4"] for r in joined_rows], dtype=np.float64)
    nodes_arr = np.asarray([r["dag_nodes"] for r in joined_rows], dtype=np.float64)
    blocks_arr = np.asarray([r["num_blocks"] for r in joined_rows], dtype=np.float64)

    rho_param_drop, p_param_drop = spearmanr(params_arr, drops_arr)
    rho_param_l4, p_param_l4 = spearmanr(params_arr, l4_arr)

    bucket_summary: list[dict[str, Any]] = []
    for label, _, _ in PARAM_BUCKETS:
        b_rows = [r for r in joined_rows if r["param_bucket"] == label]
        bucket_summary.append(
            {
                "bucket": label,
                "n": len(b_rows),
                "drop_pct": _stats([r["drop_pct"] for r in b_rows]),
                "L_4": _stats([r["L_4"] for r in b_rows]),
                "mean_params": float(np.mean([r["num_params"] for r in b_rows])) if b_rows else float("nan"),
            }
        )

    # ---- Panel B: DAG Complexity / Node Scaling ----
    rho_nodes_drop, p_nodes_drop = spearmanr(nodes_arr, drops_arr)
    rho_nodes_l4, p_nodes_l4 = spearmanr(nodes_arr, l4_arr)
    rho_blocks_drop, p_blocks_drop = spearmanr(blocks_arr, drops_arr)

    # Node bins covering the entire traced DAG range (all 150/150 pairs)
    node_bins_summary: list[dict[str, Any]] = []
    bin_bounds = [(0, 17), (18, 25), (26, 36), (37, 100)]
    for lo, hi in bin_bounds:
        sub = [r for r in joined_rows if lo <= r["dag_nodes"] <= hi]
        if not sub:
            continue
        lbl = f"{min(r['dag_nodes'] for r in sub)}-{max(r['dag_nodes'] for r in sub)}"
        node_bins_summary.append(
            {
                "range": lbl,
                "n": len(sub),
                "mean_nodes": float(np.mean([r["dag_nodes"] for r in sub])),
                "drop_pct": _stats([r["drop_pct"] for r in sub]),
                "L_4": _stats([r["L_4"] for r in sub]),
            }
        )

    # ---- Panel C: Meta-Training Compute Scaling (Steps 100..1000) ----
    csv_val_rows: list[dict[str, Any]] = []
    with log_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["event"] == "val" and int(row["step"]) >= 100:
                csv_val_rows.append({"step": int(row["step"]), "val_L4": float(row["val_L_4"])})

    jsonl_types: dict[int, dict[str, float]] = {}
    with log_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            if obj.get("event") == "val" and int(obj["step"]) >= 100:
                ts = obj.get("val_type_summary", {})
                jsonl_types[int(obj["step"])] = {
                    tt: float(v["LK"]) for tt, v in ts.items()
                }

    steps_arr = np.asarray([r["step"] for r in csv_val_rows], dtype=np.float64)
    val_l4_arr = np.asarray([r["val_L4"] for r in csv_val_rows], dtype=np.float64)
    reg_arr = np.asarray([jsonl_types[int(s)]["regression"] for s in steps_arr], dtype=np.float64)
    bin_arr = np.asarray([jsonl_types[int(s)]["binary"] for s in steps_arr], dtype=np.float64)
    mc_arr = np.asarray([jsonl_types[int(s)]["multiclass"] for s in steps_arr], dtype=np.float64)

    # Fit log-linear: L(s) = a + b * ln(s)
    log_s = np.log(steps_arr)
    b_ll, a_ll = np.polyfit(log_s, val_l4_arr, deg=1)
    pred_ll = a_ll + b_ll * log_s
    ss_res_ll = float(np.sum((val_l4_arr - pred_ll) ** 2))
    ss_tot = float(np.sum((val_l4_arr - val_l4_arr.mean()) ** 2))
    r2_ll = 1.0 - ss_res_ll / max(ss_tot, 1e-12)

    # Fit power-law: L(s) = c * s^(-alpha) => ln(L) = ln(c) - alpha * ln(s)
    log_l = np.log(val_l4_arr)
    slope_pl, intercept_pl = np.polyfit(log_s, log_l, deg=1)
    alpha_pl = float(-slope_pl)
    c_pl = float(math.exp(intercept_pl))
    pred_pl = c_pl * np.power(steps_arr, -alpha_pl)
    ss_res_pl = float(np.sum((val_l4_arr - pred_pl) ** 2))
    r2_pl = 1.0 - ss_res_pl / max(ss_tot, 1e-12)

    # Per-type power-law exponents
    type_scaling: dict[str, dict[str, float]] = {}
    for tt, arr in (("regression", reg_arr), ("binary", bin_arr), ("multiclass", mc_arr)):
        sl, ic = np.polyfit(log_s, np.log(arr), deg=1)
        al = float(-sl)
        cc = float(math.exp(ic))
        pr = cc * np.power(steps_arr, -al)
        tot = float(np.sum((arr - arr.mean()) ** 2))
        r2 = 1.0 - float(np.sum((arr - pr) ** 2)) / max(tot, 1e-12)
        type_scaling[tt] = {
            "step_100": float(arr[0]),
            "step_1000": float(arr[-1]),
            "rel_change_pct": float((arr[-1] - arr[0]) / arr[0] * 100.0),
            "power_law_alpha": al,
            "power_law_c": cc,
            "power_law_r2": r2,
        }

    # Check if power law extrapolates further gains (purely illustrative fit metric)
    extrap_5k_pl = float(c_pl * (5000.0 ** (-alpha_pl)))

    summary: dict[str, Any] = {
        "n_pairs": len(joined_rows),
        "panel_a_param_scaling": {
            "param_min": int(params_arr.min()),
            "param_max": int(params_arr.max()),
            "buckets": bucket_summary,
            "spearman_params_vs_drop_pct": {"rho": float(rho_param_drop), "p_value": float(p_param_drop)},
            "spearman_params_vs_L4": {"rho": float(rho_param_l4), "p_value": float(p_param_l4)},
        },
        "panel_b_dag_scaling": {
            "nodes_min": int(nodes_arr.min()),
            "nodes_max": int(nodes_arr.max()),
            "edges_min": int(min(r["dag_edges"] for r in joined_rows)),
            "edges_max": int(max(r["dag_edges"] for r in joined_rows)),
            "bins": node_bins_summary,
            "spearman_nodes_vs_drop_pct": {"rho": float(rho_nodes_drop), "p_value": float(p_nodes_drop)},
            "spearman_nodes_vs_L4": {"rho": float(rho_nodes_l4), "p_value": float(p_nodes_l4)},
            "spearman_blocks_vs_drop_pct": {"rho": float(rho_blocks_drop), "p_value": float(p_blocks_drop)},
        },
        "panel_c_compute_scaling": {
            "steps": [int(s) for s in steps_arr],
            "overall_val_L4": [float(v) for v in val_l4_arr],
            "regression_val_L4": [float(v) for v in reg_arr],
            "binary_val_L4": [float(v) for v in bin_arr],
            "multiclass_val_L4": [float(v) for v in mc_arr],
            "log_linear_fit": {
                "a": float(a_ll),
                "b": float(b_ll),
                "r2": float(r2_ll),
            },
            "power_law_fit": {
                "c": c_pl,
                "alpha": alpha_pl,
                "r2": float(r2_pl),
                "extrapolated_step_5000": extrap_5k_pl,
            },
            "per_type": type_scaling,
        },
    }

    with (eval_dir / "eval5_scalability.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # ---- Plot 3-panel publication figure (figsize=(12, 3.4), 300 DPI) ----
    _plot_fig5(joined_rows, summary, eval_dir)
    return summary


def _plot_fig5(
    joined_rows: list[dict[str, Any]],
    summary: dict[str, Any],
    eval_dir: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9.5,
            "legend.fontsize": 7.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.4), dpi=300)

    # ---- Panel A: Child Parameter Scaling ----
    ax = axes[0]
    buckets = summary["panel_a_param_scaling"]["buckets"]
    x_pos = np.arange(len(buckets))
    d_means = [b["drop_pct"]["mean"] for b in buckets]
    d_stds = [b["drop_pct"]["std"] for b in buckets]
    l4_means = [b["L_4"]["mean"] for b in buckets]
    labels = [f"{b['bucket']}\n(n={b['n']})" for b in buckets]
    colors = ["#4e79a7", "#59a14f", "#f28e2b", "#e15759"]

    bars = ax.bar(x_pos, d_means, yerr=d_stds, width=0.58, capsize=3.5, color=colors, alpha=0.88, edgecolor="white")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Relative Loss Drop (%)")
    ax.set_ylim(0, max(m + s for m, s in zip(d_means, d_stds)) * 1.24)
    rho_a = summary["panel_a_param_scaling"]["spearman_params_vs_drop_pct"]["rho"]
    p_a = summary["panel_a_param_scaling"]["spearman_params_vs_drop_pct"]["p_value"]
    ax.set_title(f"(a) Child Param Scaling ($\\rho={rho_a:+.2f}$, $p={p_a:.2f}$)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    for bar, dm in zip(bars, d_means):
        ax.text(bar.get_x() + bar.get_width() / 2.0, dm * 0.42, f"{dm:.1f}%", ha="center", va="center", fontsize=7.8, fontweight="bold", color="white")

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.plot(x_pos, l4_means, color="#222222", marker="o", linewidth=1.8, markersize=4.5, label="Final $L_4$")
    ax_r.set_ylabel("Mean Final $L_4$", color="#222222", fontsize=8.5)
    ax_r.set_ylim(0.35, 0.85)
    ax_r.legend(loc="upper right", frameon=True, framealpha=0.9)

    # ---- Panel B: DAG Complexity / Node Scaling ----
    ax = axes[1]
    fam_colors = {
        "mlp": "#1f77b4",
        "resnet": "#ff7f0e",
        "swiglu": "#2ca02c",
        "feature_tokenizer": "#d62728",
        "bottleneck": "#9467bd",
        "hybrid": "#8c564b",
    }
    for fam, col in fam_colors.items():
        pts = [r for r in joined_rows if r["family"] == fam]
        if pts:
            ax.scatter(
                [r["dag_nodes"] for r in pts],
                [r["drop_pct"] for r in pts],
                s=22,
                alpha=0.55,
                color=col,
                label=fam,
            )

    nb = summary["panel_b_dag_scaling"]["bins"]
    bx = np.asarray([b["mean_nodes"] for b in nb])
    bm = np.asarray([b["drop_pct"]["mean"] for b in nb])
    bs = np.asarray([b["drop_pct"]["std"] for b in nb])
    ax.plot(bx, bm, color="black", marker="s", linewidth=2.0, markersize=4.5, label="Binned mean", zorder=5)
    ax.fill_between(bx, bm - bs, bm + bs, color="black", alpha=0.12, zorder=4)
    rho_b = summary["panel_b_dag_scaling"]["spearman_nodes_vs_drop_pct"]["rho"]
    p_b = summary["panel_b_dag_scaling"]["spearman_nodes_vs_drop_pct"]["p_value"]
    ax.set_xlabel("Traced torch.fx DAG Nodes $|V|$")
    ax.set_ylabel("Relative Loss Drop (%)")
    ax.set_ylim(-6, 94)
    ax.set_title(f"(b) DAG Node Scaling ($\\rho={rho_b:+.2f}$, $p={p_b:.2f}$)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(ncol=3, loc="upper center", frameon=True, framealpha=0.92, fontsize=6.0, columnspacing=0.8, handletextpad=0.3)

    # ---- Panel C: Meta-Training Compute Scaling ----
    ax = axes[2]
    pc = summary["panel_c_compute_scaling"]
    steps = np.asarray(pc["steps"], dtype=np.float64)
    ax.plot(steps, pc["overall_val_L4"], "o-", color="black", linewidth=2.0, markersize=4.5, label="Overall $L_4$")
    ax.plot(steps, pc["regression_val_L4"], "^--", color="#1f77b4", linewidth=1.3, markersize=3.8, label="Regression")
    ax.plot(steps, pc["binary_val_L4"], "s--", color="#2ca02c", linewidth=1.3, markersize=3.8, label="Binary")
    ax.plot(steps, pc["multiclass_val_L4"], "d--", color="#d62728", linewidth=1.3, markersize=3.8, label="Multiclass")

    pl = pc["power_law_fit"]
    s_dense = np.logspace(np.log10(100), np.log10(1000), 100)
    y_fit = pl["c"] * np.power(s_dense, -pl["alpha"])
    ax.plot(
        s_dense,
        y_fit,
        color="#ff7f0e",
        linewidth=1.8,
        linestyle=":",
        label=f"Fit: ${pl['c']:.2f}\\,s^{{-{pl['alpha']:.3f}}}$ ($R^2={pl['r2']:.2f}$)",
    )
    ax.set_xscale("log")
    ax.set_xticks([100, 200, 400, 600, 1000])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Meta-Training Step (log scale)")
    ax.set_ylabel("Unseen Validation $L_4$")
    ax.set_ylim(0.20, 1.24)
    ax.set_title(f"(c) Compute Scaling ($\\alpha={pl['alpha']:.3f}$)")
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax.legend(ncol=3, loc="center", bbox_to_anchor=(0.50, 0.21), frameon=True, framealpha=0.95, fontsize=5.8, columnspacing=0.6, handletextpad=0.3)

    fig.tight_layout(w_pad=1.8)
    pdf_path = eval_dir / "fig5_scalability.pdf"
    png_path = eval_dir / "fig5_scalability.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path)
    plt.close(fig)
    print(f"Saved: {pdf_path} and {png_path}")


def main() -> None:
    s = run_scalability_analysis()
    print("\n=== PANEL A: Child Parameter Scaling ===")
    for b in s["panel_a_param_scaling"]["buckets"]:
        print(
            f"  {b['bucket']:9s} (n={b['n']:2d}, mean_p={b['mean_params']:8,.0f}): "
            f"drop={b['drop_pct']['mean']:+.2f} +/- {b['drop_pct']['std']:.2f}%  "
            f"L_4={b['L_4']['mean']:.4f} +/- {b['L_4']['std']:.4f}"
        )
    ra = s["panel_a_param_scaling"]["spearman_params_vs_drop_pct"]
    ra4 = s["panel_a_param_scaling"]["spearman_params_vs_L4"]
    print(f"  Spearman(params, drop%): rho={ra['rho']:+.4f} (p={ra['p_value']:.4f})")
    print(f"  Spearman(params, L_4)  : rho={ra4['rho']:+.4f} (p={ra4['p_value']:.4f})")

    print("\n=== PANEL B: DAG Complexity / Node Scaling ===")
    pb = s["panel_b_dag_scaling"]
    print(f"  Node range: [{pb['nodes_min']}, {pb['nodes_max']}], Edge range: [{pb['edges_min']}, {pb['edges_max']}]")
    for nb in pb["bins"]:
        print(
            f"  nodes {nb['range']:6s} (n={nb['n']:2d}, mean={nb['mean_nodes']:4.1f}): "
            f"drop={nb['drop_pct']['mean']:+.2f} +/- {nb['drop_pct']['std']:.2f}%  "
            f"L_4={nb['L_4']['mean']:.4f} +/- {nb['L_4']['std']:.4f}"
        )
    rb = pb["spearman_nodes_vs_drop_pct"]
    rb4 = pb["spearman_nodes_vs_L4"]
    rbl = pb["spearman_blocks_vs_drop_pct"]
    print(f"  Spearman(nodes, drop%) : rho={rb['rho']:+.4f} (p={rb['p_value']:.4f})")
    print(f"  Spearman(nodes, L_4)   : rho={rb4['rho']:+.4f} (p={rb4['p_value']:.4f})")
    print(f"  Spearman(blocks, drop%): rho={rbl['rho']:+.4f} (p={rbl['p_value']:.4f})")

    print("\n=== PANEL C: Meta-Training Compute Scaling ===")
    pc = s["panel_c_compute_scaling"]
    print(
        f"  Overall val L_4: step 100={pc['overall_val_L4'][0]:.4f} -> "
        f"step 1000={pc['overall_val_L4'][-1]:.4f}"
    )
    ll = pc["log_linear_fit"]
    pl = pc["power_law_fit"]
    print(f"  Log-linear fit: L(s) = {ll['a']:.4f} {ll['b']:+.4f} * ln(s)  (R^2={ll['r2']:.4f})")
    print(
        f"  Power-law fit : L(s) = {pl['c']:.4f} * s^(-{pl['alpha']:.4f})  "
        f"(R^2={pl['r2']:.4f}, extrap@5000={pl['extrapolated_step_5000']:.4f})"
    )
    for tt, d in pc["per_type"].items():
        print(
            f"  {tt:11s}: {d['step_100']:.4f} -> {d['step_1000']:.4f} "
            f"({d['rel_change_pct']:+.1f}%), alpha={d['power_law_alpha']:.4f}, R^2={d['power_law_r2']:.4f}"
        )


if __name__ == "__main__":
    main()
