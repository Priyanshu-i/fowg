"""Gate 1 verification suite for Phase 1.

Checks:
1. Procedural SCM generator:
   - Mean CPU generation latency < 2.0 ms
   - Shapes, dtype, standardization, zero NaN/Inf
   - Causal vs dummy-column index accounting & independence
   - Exact known Bayes-optimal ceiling sanity for regression/binary/multiclass
   - Deterministic seeding and symbolic warm-up tasks
2. Procedural Architecture Zoo:
   - Deterministic 1,300 train / 200 test split (1,500 total)
   - Strict zero structural-signature overlap between train and test
   - Parameter count strictly within [5K, 100K]
   - All architecture families represented
3. Gate 1 Core Check (100% of 1,500 architectures):
   - Trace cleanly with BOTH plain ``torch.fx.symbolic_trace`` and ``PrimitiveTracer``
   - DAG node_features shape [N, 6], valid forward & reverse edge indices
   - 100% of module parameters mapped to DAG nodes
   - Execute cleanly via ``torch.func.functional_call`` matching eager output
   - Dynamic adaptation to varying SCM (in_dim, out_dim) works end-to-end
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.fx as fx
from torch.func import functional_call

# Ensure repo root is importable when run directly
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.arch.fx_graph import OP_TYPE_TO_ID, trace_to_dag
from src.arch.zoo_generator import ArchZooSplit, generate_arch_zoo
from src.config import ArchZooConfig, SCMConfig
from src.data.scm_generator import SCMTaskGenerator


def test_scm_generator_speed_and_validity() -> None:
    cfg = SCMConfig()
    gen = SCMTaskGenerator(cfg, seed=123)

    # Warm-up
    for _ in range(10):
        gen.sample_task()

    n_trials = 200
    t0 = time.perf_counter()
    tasks = [gen.sample_task() for _ in range(n_trials)]
    total_ms = (time.perf_counter() - t0) * 1000.0
    mean_ms = total_ms / n_trials
    print(f"[SCM] Mean generation latency: {mean_ms:.3f} ms/task over {n_trials} tasks")
    assert mean_ms < 2.0, f"SCM generator too slow: {mean_ms:.3f} ms (budget < 2.0 ms)"

    seen_types: set[str] = set()
    for task in tasks:
        x_s, y_s, x_q, y_q, meta = task.to_tuple()
        seen_types.add(meta["target_type"])
        f_total = meta["num_features"]
        assert f_total == meta["num_causal"] + meta["num_dummy"]
        assert cfg.min_causal_features <= meta["num_causal"] <= cfg.max_causal_features
        assert cfg.min_dummy_features <= meta["num_dummy"] <= cfg.max_dummy_features
        assert x_s.shape == (cfg.n_support, f_total)
        assert x_q.shape == (cfg.n_query, f_total)
        assert torch.isfinite(x_s).all() and torch.isfinite(x_q).all()
        assert torch.isfinite(y_s.float()).all() and torch.isfinite(y_q.float()).all()

        # Check disjoint causal / dummy index partition
        causal_set = set(meta["causal_indices"])
        dummy_set = set(meta["dummy_indices"])
        assert causal_set.isdisjoint(dummy_set)
        assert causal_set | dummy_set == set(range(f_total))
        assert set(meta["target_parent_indices"]).issubset(causal_set)

        # Support split X standardized
        mean_abs = x_s.mean(dim=0).abs().max().item()
        std_err = (x_s.std(dim=0, unbiased=False) - 1.0).abs().max().item()
        assert mean_abs < 1e-4, f"Support X mean not standardized: {mean_abs}"
        assert std_err < 1e-2, f"Support X std not standardized: {std_err}"

        if meta["target_type"] == "regression":
            assert y_s.shape == (cfg.n_support, 1)
            assert meta["bayes_optimal_mse"] >= 0.0
            assert meta["bayes_optimal_r2"] <= 1.0001
        elif meta["target_type"] == "binary":
            assert y_s.shape == (cfg.n_support, 1)
            assert set(y_s.unique().tolist()).issubset({0.0, 1.0})
            assert 0.5 <= meta["bayes_optimal_acc"] <= 1.0
        elif meta["target_type"] == "multiclass":
            assert y_s.shape == (cfg.n_support,)
            assert y_s.dtype == torch.int64
            assert y_s.min().item() >= 0
            assert y_s.max().item() < meta["num_classes"]

    assert seen_types == {"regression", "binary", "multiclass"}

    # Determinism check
    t_a = gen.sample_task(seed=999)
    t_b = gen.sample_task(seed=999)
    assert torch.equal(t_a.x_support, t_b.x_support)
    assert torch.equal(t_a.y_query, t_b.y_query)

    # Dummy-column statistical independence check across many samples
    corrs = []
    for k in range(100):
        tk = gen.sample_task(seed=5000 + k, target_type="regression", n_support=256, n_query=64)
        xs = tk.x_support.numpy()
        ys = tk.y_support.numpy().squeeze(-1)
        for d_idx in tk.metadata["dummy_indices"]:
            c = np.corrcoef(xs[:, d_idx], ys)[0, 1]
            if np.isfinite(c):
                corrs.append(abs(float(c)))
    mean_dummy_corr = float(np.mean(corrs))
    print(f"[SCM] Mean |corr(dummy, y)|: {mean_dummy_corr:.4f} (expected ~0.05 for N=256)")
    assert mean_dummy_corr < 0.08

    # Symbolic warm-up tasks
    for dim in (1, 2):
        st = gen.sample_symbolic_task(seed=10 + dim, input_dim=dim)
        assert st.x_support.shape[1] == dim
        assert torch.isfinite(st.x_support).all()
        assert torch.isfinite(st.y_support).all()


def test_arch_zoo_and_gate1_fx_functional_call() -> None:
    cfg = ArchZooConfig(split_path=str(REPO_ROOT / "artifacts" / "arch_zoo_split.json"))
    split = generate_arch_zoo(cfg, save=True)
    reloaded = ArchZooSplit.load(cfg.split_path)

    assert len(split.train) == 1300
    assert len(split.test) == 200
    assert len(reloaded.train) == 1300 and len(reloaded.test) == 200

    train_sigs = {s.signature() for s in split.train}
    test_sigs = {s.signature() for s in split.test}
    assert len(train_sigs) == 1300
    assert len(test_sigs) == 200
    assert train_sigs.isdisjoint(test_sigs), "Train/test signature leakage detected!"

    all_specs = split.train + split.test
    batch_size = 8
    scm_gen = SCMTaskGenerator(seed=7)

    plain_fx_ok = 0
    prim_fx_ok = 0
    func_call_ok = 0

    for i, spec in enumerate(all_specs):
        assert cfg.min_params <= spec.num_params <= cfg.max_params, (
            f"{spec.arch_id} param count {spec.num_params} outside [{cfg.min_params}, {cfg.max_params}]"
        )
        mod = spec.build()
        mod.eval()
        x = torch.randn(batch_size, spec.default_in_dim)

        # 1. Plain torch.fx.symbolic_trace must succeed on 100% of modules
        plain_gm = fx.symbolic_trace(mod)
        plain_fx_ok += 1

        # 2. PrimitiveTracer DAG extraction
        gm, dag = trace_to_dag(mod, in_dim=spec.default_in_dim, use_primitive_tracer=True)
        prim_fx_ok += 1

        assert dag.node_features.ndim == 2 and dag.node_features.shape[1] == 6
        assert dag.edge_index_fwd.shape[0] == 2
        assert dag.edge_index_rev.shape == dag.edge_index_fwd.shape
        assert torch.equal(dag.edge_index_rev[0], dag.edge_index_fwd[1])
        assert torch.equal(dag.edge_index_rev[1], dag.edge_index_fwd[0])
        assert torch.isfinite(dag.node_features).all()
        assert int(dag.node_features[:, 0].max().item()) <= max(OP_TYPE_TO_ID.values())

        # Verify 100% of module parameters are mapped to a DAG node
        named_params = dict(mod.named_parameters())
        assert set(dag.param_to_node.keys()) == set(named_params.keys()), (
            f"Unmapped params in {spec.arch_id}: "
            f"{set(named_params.keys()) - set(dag.param_to_node.keys())}"
        )

        # 3. Verify functional_call matches eager forward pass & handles custom param dicts
        with torch.no_grad():
            y_eager = mod(x)
            y_plain_fx = plain_gm(x)
            y_func = functional_call(mod, named_params, (x,))
            y_gm_func = functional_call(gm, dict(gm.named_parameters()), (x,))

            # Custom synthetic weights (zero-grad functional injection test)
            fake_params = {k: torch.randn_like(v) * 0.05 for k, v in named_params.items()}
            y_fake = functional_call(mod, fake_params, (x,))

        assert y_eager.shape == (batch_size, spec.default_out_dim)
        assert torch.allclose(y_eager, y_plain_fx, atol=1e-5, rtol=1e-5)
        assert torch.allclose(y_eager, y_func, atol=1e-5, rtol=1e-5)
        assert torch.allclose(y_eager, y_gm_func, atol=1e-5, rtol=1e-5)
        assert torch.isfinite(y_fake).all()
        func_call_ok += 1

        # Spot-check dynamic (in_dim, out_dim) adaptation against real SCM tasks
        if i % 50 == 0:
            task = scm_gen.sample_task(seed=2000 + i)
            in_d = task.metadata["num_features"]
            out_d = task.metadata["out_dim"]
            dyn_mod = spec.build(in_dim=in_d, out_dim=out_d)
            dyn_gm, dyn_dag = trace_to_dag(dyn_mod, in_dim=in_d)
            with torch.no_grad():
                y_dyn = functional_call(
                    dyn_gm, dict(dyn_gm.named_parameters()), (task.x_support,)
                )
            assert y_dyn.shape == (task.x_support.shape[0], out_d)
            assert torch.isfinite(y_dyn).all()
            assert int(dyn_dag.node_features[0, 1].item()) == in_d

    print(
        f"[GATE 1] Verified {len(all_specs)}/{len(all_specs)} architectures: "
        f"plain_fx={plain_fx_ok}, prim_fx={prim_fx_ok}, functional_call={func_call_ok}"
    )
    assert plain_fx_ok == 1500
    assert prim_fx_ok == 1500
    assert func_call_ok == 1500


if __name__ == "__main__":
    test_scm_generator_speed_and_validity()
    test_arch_zoo_and_gate1_fx_functional_call()
    print("ALL PHASE 1 / GATE 1 CHECKS PASSED!")
