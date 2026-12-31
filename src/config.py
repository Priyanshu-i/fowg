"""Central configuration dataclasses for MetaNN."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import json


@dataclass
class SCMConfig:
    """Configuration for procedural Structural Causal Model (SCM) task generation."""

    min_causal_features: int = 5
    max_causal_features: int = 32
    min_dummy_features: int = 3
    max_dummy_features: int = 5
    min_nodes: int = 12
    max_nodes: int = 48
    n_support: int = 128
    n_query: int = 128
    edge_prob: float = 0.25
    noise_std_min: float = 0.05
    noise_std_max: float = 0.35
    parent_min: int = 1
    parent_max: int = 4
    target_parents_min: int = 2
    target_parents_max: int = 6
    target_types: tuple[str, ...] = ("regression", "binary", "multiclass")
    target_type_probs: tuple[float, ...] = (0.5, 0.3, 0.2)
    min_classes: int = 3
    max_classes: int = 5
    shuffle_columns: bool = True
    standardize_x: bool = True
    standardize_y_regression: bool = True
    clip_value: float = 10.0


@dataclass
class ArchZooConfig:
    """Configuration for the procedural PyTorch architecture zoo."""

    num_train_archs: int = 1300
    num_test_archs: int = 200
    default_in_dim: int = 20
    default_out_dim: int = 1
    min_params: int = 5_000
    max_params: int = 100_000
    min_depth: int = 2
    max_depth: int = 8
    allowed_widths: tuple[int, ...] = (16, 24, 32, 48, 64, 80, 96, 112, 128)
    allowed_activations: tuple[str, ...] = ("gelu", "silu")
    allowed_norms: tuple[str, ...] = ("layernorm", "rmsnorm")
    families: tuple[str, ...] = (
        "mlp",
        "resnet",
        "swiglu",
        "feature_tokenizer",
        "bottleneck",
        "hybrid",
    )
    seed: int = 42
    split_path: str = "artifacts/arch_zoo_split.json"


@dataclass
class MetaTrainConfig:
    """Configuration for outer-loop meta-training of CreatorModel."""

    mode: str = "scm"  # "symbolic" or "scm"
    run_name: str = "scm_baseline"
    steps: int = 5000
    meta_batch_size: int = 4
    grad_accum_steps: int = 1
    k_steps: int = 4
    lr: float = 3e-4
    min_lr: float = 1e-5
    weight_decay: float = 1e-2
    warmup_steps: int = 100
    grad_clip: float = 1.0
    w_0: float = 0.25
    gamma: float = 0.8
    lambda_dw: float = 1e-4
    smooth_l1_beta: float = 1.0
    eval_every: int = 100
    save_every: int = 500
    log_every: int = 20
    num_val_tasks: int = 24
    use_reverse_edges: bool = True
    bf16: bool = True
    seed: int = 42
    zoo_split_path: str = "artifacts/arch_zoo_split.json"
    log_dir: str = "artifacts/logs"
    ckpt_dir: str = "artifacts/checkpoints"


@dataclass
class ProjectConfig:
    """Top-level configuration container for the entire pipeline."""

    seed: int = 42
    device: str = "cuda"
    dtype: str = "bfloat16"
    scm: SCMConfig = field(default_factory=SCMConfig)
    zoo: ArchZooConfig = field(default_factory=ArchZooConfig)
    train: MetaTrainConfig = field(default_factory=MetaTrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_json(cls, path: str | Path) -> "ProjectConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            raw = json.load(f)
        scm = SCMConfig(**raw.get("scm", {}))
        zoo = ArchZooConfig(**raw.get("zoo", {}))
        train = MetaTrainConfig(**raw.get("train", {}))
        return cls(
            seed=raw.get("seed", 42),
            device=raw.get("device", "cuda"),
            dtype=raw.get("dtype", "bfloat16"),
            scm=scm,
            zoo=zoo,
            train=train,
        )
