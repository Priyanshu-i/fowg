"""Generate and inspect the deterministic 1,300 train / 200 test architecture zoo."""

from __future__ import annotations

from collections import Counter

from src.arch.fx_graph import trace_to_dag
from src.arch.zoo_generator import generate_arch_zoo
from src.config import ArchZooConfig


def main() -> None:
    cfg = ArchZooConfig()
    split = generate_arch_zoo(cfg, save=True)
    print(f"Saved architecture zoo split to: {cfg.split_path}")
    print(f"Train architectures: {len(split.train)}")
    print(f"Test  architectures: {len(split.test)}")

    train_fams = Counter(s.family for s in split.train)
    test_fams = Counter(s.family for s in split.test)
    print("Train families:", dict(sorted(train_fams.items())))
    print("Test  families:", dict(sorted(test_fams.items())))

    all_params = [s.num_params for s in split.train + split.test]
    print(f"Param count range: [{min(all_params):,}, {max(all_params):,}]")

    # Quick sample DAG stats across families
    seen = set()
    for s in split.train:
        if s.family in seen:
            continue
        seen.add(s.family)
        mod = s.build()
        _, dag = trace_to_dag(mod)
        print(
            f"  Sample {s.family:<18s} params={s.num_params:6,d} "
            f"nodes={dag.num_nodes:2d} edges={dag.num_edges:2d} "
            f"mapped_params={len(dag.param_to_node):2d}/{len(dict(mod.named_parameters())):2d}"
        )


if __name__ == "__main__":
    main()
