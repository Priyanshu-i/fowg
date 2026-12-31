"""Gate 2 verification suite for Phase 2.

Verifies:
1. Creator parameter count strictly in [10M, 25M] (+ BF16/FP16 footprint in MB).
2. Shape & family coverage across all 6 architecture families and all 3 task types
   (regression, binary, multiclass) with exact parameter key & shape matches.
3. Activation stability at W_0 across deep (depth=8) networks (0.1 < std < 10.0).
4. Strict zero-grad inference proof: zero .grad attributes on child weights and
   warm GPU inference latency < 30 ms for K=4 steps.
5. Worst-case RTX 2050 VRAM budget check: meta_batch_size=2, K=4, BF16 autocast
   with full outer-loop forward + backward + AdamW step -> peak VRAM < 3.0 GB.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
from torch.func import functional_call

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.arch.fx_graph import trace_to_dag
from src.arch.zoo_generator import ArchSpec, ArchZooSplit
from src.data.scm_generator import SCMTaskGenerator
from src.model.creator import CreatorModel
from src.model.forward_updater import compute_task_loss


def _get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_creator_param_count(creator: CreatorModel) -> None:
    counts = creator.component_param_counts()
    total = counts["total"]
    bf16_mb = total * 2 / (1024 * 1024)
    print(
        f"[PARAMS] encoder={counts['graph_encoder']:,} "
        f"decoder={counts['weight_decoder']:,} "
        f"updater={counts['forward_updater']:,} "
        f"total={total:,} ({bf16_mb:.2f} MB in BF16/FP16)"
    )
    assert 10_000_000 <= total <= 25_000_000, (
        f"Creator param count {total:,} outside [10M, 25M] budget!"
    )


def test_shape_and_family_coverage(
    creator: CreatorModel,
    split: ArchZooSplit,
    scm_gen: SCMTaskGenerator,
    device: torch.device,
) -> None:
    families = ("mlp", "resnet", "swiglu", "feature_tokenizer", "bottleneck", "hybrid")
    task_types = ("regression", "binary", "multiclass")

    for fam_idx, fam in enumerate(families):
        spec = next(s for s in split.test if s.family == fam)
        tt = task_types[fam_idx % len(task_types)]
        task = scm_gen.sample_task(seed=100 + fam_idx, target_type=tt)
        in_dim = task.metadata["num_features"]
        out_dim = task.metadata["out_dim"]
        n_classes = task.metadata["num_classes"]

        child = spec.build(in_dim=in_dim, out_dim=out_dim).to(device)
        _, dag = trace_to_dag(child, in_dim=in_dim)
        x_s = task.x_support.to(device)
        y_s = task.y_support.to(device)

        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=(device.type == "cuda"),
        ):
            out = creator(
                child,
                dag,
                x_s,
                y_s,
                num_steps=4,
                target_type=tt,
                num_classes=n_classes,
            )

        expected_params = dict(child.named_parameters())
        assert set(out.w_final.keys()) == set(expected_params.keys())
        for k, v in out.w_final.items():
            assert v.shape == expected_params[k].shape, (
                f"Shape mismatch for {fam}.{k}: {v.shape} vs {expected_params[k].shape}"
            )
            assert torch.isfinite(v).all(), f"Non-finite weight in {fam}.{k}"

        assert len(out.weights_per_step) == 5  # W_0..W_4
        assert len(out.step_losses) == 5
        assert len(out.delta_l2_per_step) == 4
        for l_t in out.step_losses:
            assert torch.isfinite(l_t).all(), f"Non-finite step loss in {fam}/{tt}"

        # Also verify ablation flag use_reverse_edges=False works cleanly
        w_norev, losses_norev = creator.infer_weights(
            child,
            dag,
            x_s,
            y_s,
            K=2,
            target_type=tt,
            num_classes=n_classes,
            use_reverse_edges=False,
        )
        assert set(w_norev.keys()) == set(expected_params.keys())
        assert len(losses_norev) == 3

        print(
            f"[FAMILY] {fam:<18s} ({tt:<10s}) nodes={dag.num_nodes:2d} "
            f"params={sum(p.numel() for p in child.parameters()):6,d} "
            f"step_losses={[round(float(x.item()), 4) for x in out.step_losses]}"
        )


def test_w0_activation_stability_depth8(
    creator: CreatorModel,
    scm_gen: SCMTaskGenerator,
    device: torch.device,
) -> None:
    task = scm_gen.sample_task(seed=777, target_type="regression", num_causal=20, num_dummy=4)
    in_dim = task.metadata["num_features"]
    x_s = task.x_support.to(device)
    y_s = task.y_support.to(device)

    deep_specs = [
        ArchSpec(
            arch_id="deep_mlp_8",
            family="mlp",
            widths=[64],
            activation="gelu",
            stem_norm=None,
            head_norm=None,
            blocks=[{"type": "mlp", "dim": 64, "activation": "gelu", "norm": None} for _ in range(6)],
            default_in_dim=in_dim,
            default_out_dim=1,
            num_params=0,
        ),
        ArchSpec(
            arch_id="deep_resnet_8",
            family="resnet",
            widths=[64],
            activation="silu",
            stem_norm="rmsnorm",
            head_norm="rmsnorm",
            blocks=[
                {
                    "type": "resnet",
                    "dim": 64,
                    "hidden_dim": 64,
                    "activation": "silu",
                    "norm": "rmsnorm",
                    "pre_norm": True,
                }
                for _ in range(6)
            ],
            default_in_dim=in_dim,
            default_out_dim=1,
            num_params=0,
        ),
    ]

    for spec in deep_specs:
        child = spec.build(in_dim=in_dim, out_dim=1).to(device)
        _, dag = trace_to_dag(child, in_dim=in_dim)
        with torch.no_grad():
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda"),
            ):
                out = creator(
                    child,
                    dag,
                    x_s,
                    y_s,
                    num_steps=1,
                    target_type="regression",
                    collect_human_stats=True,
                )
                y_pred = functional_call(child, out.weights_per_step[0], (x_s,))

        assert torch.isfinite(y_pred).all(), f"Non-finite output for {spec.arch_id}"
        w0_stats = out.act_stats_per_step[0]
        # Check Linear & Norm layer activation stds at W_0
        stds = [
            v["std"]
            for k, v in w0_stats.items()
            if ("head" != k and "blocks" in k or "stem" in k)
        ]
        min_std, max_std = min(stds), max(stds)
        out_std = float(y_pred.float().std(unbiased=False).item())
        print(
            f"[W0 STABILITY] {spec.arch_id:<14s} layer_std=[{min_std:.3f}, {max_std:.3f}] "
            f"output_std={out_std:.3f}"
        )
        assert min_std > 0.1 and max_std < 10.0, (
            f"Unstable W_0 activation stds in {spec.arch_id}: [{min_std:.3f}, {max_std:.3f}]"
        )


def test_zero_grad_inference_and_latency(
    creator: CreatorModel,
    split: ArchZooSplit,
    scm_gen: SCMTaskGenerator,
    device: torch.device,
) -> None:
    spec = next(s for s in split.test if s.family == "resnet")
    task = scm_gen.sample_task(seed=321, target_type="regression")
    child = spec.build(in_dim=task.metadata["num_features"], out_dim=1).to(device)
    _, dag = trace_to_dag(child, in_dim=task.metadata["num_features"])
    x_s = task.x_support.to(device)
    y_s = task.y_support.to(device)

    # Ensure zero grads beforehand
    for p in child.parameters():
        p.grad = None

    # Benchmark deployment-style inference (native BF16 + CUDA Graph on CUDA)
    import copy

    if device.type == "cuda":
        infer_creator = copy.deepcopy(creator).to(device, dtype=torch.bfloat16).eval()
        infer_child = copy.deepcopy(child).to(device, dtype=torch.bfloat16).eval()
        infer_xs = x_s.to(torch.bfloat16)
        infer_ys = y_s.to(torch.bfloat16)
    else:
        infer_creator, infer_child, infer_xs, infer_ys = creator, child, x_s, y_s

    # Warm-up (also captures CUDA Graph once for this architecture/shape)
    for _ in range(5):
        infer_creator.infer_weights(infer_child, dag, infer_xs, infer_ys, K=4, target_type="regression")
    if device.type == "cuda":
        torch.cuda.synchronize()

    n_runs = 50
    t0 = time.perf_counter()
    for _ in range(n_runs):
        w_final, step_losses = infer_creator.infer_weights(
            infer_child, dag, infer_xs, infer_ys, K=4, target_type="regression"
        )
    if device.type == "cuda":
        torch.cuda.synchronize()
    mean_ms = (time.perf_counter() - t0) * 1000.0 / n_runs

    # Verify CUDA Graph replay matches eager reference on a DIFFERENT task!
    if device.type == "cuda":
        tk2 = scm_gen.sample_task(
            seed=999,
            target_type="regression",
            num_causal=task.metadata["num_causal"],
            num_dummy=task.metadata["num_dummy"],
        )
        xs2 = tk2.x_support.to(device, dtype=torch.bfloat16)
        ys2 = tk2.y_support.to(device, dtype=torch.bfloat16)
        w_cg, l_cg = infer_creator.infer_weights(
            infer_child, dag, xs2, ys2, K=4, target_type="regression", use_cuda_graph=True
        )
        w_eg, l_eg = infer_creator.infer_weights(
            infer_child, dag, xs2, ys2, K=4, target_type="regression", use_cuda_graph=False
        )
        max_w_diff = max((w_cg[k] - w_eg[k]).abs().max().item() for k in w_cg)
        assert max_w_diff < 1e-1, f"CUDAGraph vs eager mismatch: max_diff={max_w_diff}"
        print(f"[CUDAGRAPH MATCH] new-task max |W_cg - W_eager| = {max_w_diff:.5f}")
        infer_creator.clear_inference_cache()
        del infer_creator

    # Verify zero .grad on child parameters AND returned weights have requires_grad=False
    for name, p in infer_child.named_parameters():
        assert p.grad is None, f"Unexpected .grad created on child param {name}!"
    for name, w in w_final.items():
        assert not w.requires_grad, f"Inferred weight {name} unexpectedly tracks grad!"
        assert w.grad is None

    print(
        f"[ZERO-GRAD INFER] K=4 mean latency={mean_ms:.2f} ms on {device.type} (BF16 + CUDA Graph) "
        f"| step_losses={[round(v, 4) for v in step_losses]}"
    )
    if device.type == "cuda":
        assert mean_ms < 30.0, f"Inference latency {mean_ms:.2f} ms exceeded 30 ms budget!"


def test_vram_budget_meta_training_step(
    creator: CreatorModel,
    split: ArchZooSplit,
    scm_gen: SCMTaskGenerator,
    device: torch.device,
) -> None:
    if device.type != "cuda":
        print("[VRAM] CUDA unavailable; skipping GPU peak VRAM check.")
        return

    creator.train()
    optimizer = torch.optim.AdamW(creator.parameters(), lr=3e-4)

    # Pick the two largest architectures in train split for worst-case VRAM stress test
    largest = sorted(split.train, key=lambda s: s.num_params, reverse=True)[:2]
    tasks = [
        scm_gen.sample_task(seed=900 + i, target_type="regression")
        for i in range(2)
    ]

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    optimizer.zero_grad(set_to_none=True)
    meta_loss_total = torch.zeros((), device=device)
    gamma = 0.8
    lam_dw = 1e-4
    K = 4

    for spec, task in zip(largest, tasks):
        in_dim = task.metadata["num_features"]
        child = spec.build(in_dim=in_dim, out_dim=1).to(device)
        _, dag = trace_to_dag(child, in_dim=in_dim)
        x_s = task.x_support.to(device)
        y_s = task.y_support.to(device)
        x_q = task.x_query.to(device)
        y_q = task.y_query.to(device)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = creator(
                child, dag, x_s, y_s, num_steps=K, target_type="regression"
            )
            task_meta_loss = torch.zeros((), device=device)
            for k in range(1, K + 1):
                y_q_hat = functional_call(child, out.weights_per_step[k], (x_q,))
                l_k = compute_task_loss(y_q_hat, y_q, target_type="regression")
                task_meta_loss = task_meta_loss + (gamma ** (K - k)) * l_k
                task_meta_loss = task_meta_loss + lam_dw * out.delta_l2_per_step[k - 1]
            meta_loss_total = meta_loss_total + task_meta_loss / len(largest)

    meta_loss_total.backward()
    torch.nn.utils.clip_grad_norm_(creator.parameters(), 1.0)
    optimizer.step()
    torch.cuda.synchronize()

    peak_bytes = torch.cuda.max_memory_allocated(device)
    peak_gb = peak_bytes / (1024**3)
    arch_info = [(s.arch_id, s.num_params) for s in largest]
    print(
        f"[VRAM] Worst-case meta_batch_size=2 K=4 BF16 on {arch_info}: "
        f"peak={peak_gb:.3f} GB (budget < 3.0 GB), meta_loss={float(meta_loss_total.item()):.4f}"
    )
    assert torch.isfinite(meta_loss_total).all(), "Meta-loss was non-finite!"
    assert peak_gb < 3.0, f"Peak VRAM {peak_gb:.3f} GB exceeded 3.0 GB RTX 2050 budget!"


def main() -> None:
    torch.manual_seed(42)
    device = _get_device()
    print(f"[DEVICE] Running Gate 2 tests on: {device}")

    split = ArchZooSplit.load(REPO_ROOT / "artifacts" / "arch_zoo_split.json")
    scm_gen = SCMTaskGenerator(seed=42)
    creator = CreatorModel().to(device)

    test_creator_param_count(creator)
    test_shape_and_family_coverage(creator, split, scm_gen, device)
    test_w0_activation_stability_depth8(creator, scm_gen, device)
    test_zero_grad_inference_and_latency(creator, split, scm_gen, device)
    test_vram_budget_meta_training_step(creator, split, scm_gen, device)
    print("ALL PHASE 2 / GATE 2 CHECKS PASSED!")


if __name__ == "__main__":
    main()
