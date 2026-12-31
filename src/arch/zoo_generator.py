"""Procedural generator for 1,500+ diverse valid PyTorch tabular architectures.

Produces a deterministic split (1,300 train / 200 unseen held-out test) stored as
lightweight JSON specs (zero static checkpoint zoos) covering:
- Standard MLPs (uniform, widening, tapering)
- Pre-norm / Post-norm Tabular ResNets
- SwiGLU Feed-Forward Networks
- Feature-Tokenizer-style token-mixing blocks
- Bottleneck Autoencoder-like / hourglass networks
- Hybrid mixed-block architectures
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.arch.primitives import (
    LayerNorm,
    Linear,
    ResidualAdd,
    SwiGLU,
    make_activation,
    make_norm,
)
from src.config import ArchZooConfig


# ---------------------------------------------------------------------------
# Modular building blocks composed strictly from src.arch.primitives
# ---------------------------------------------------------------------------


class MLPBlock(nn.Module):
    """Linear -> optional Norm -> Activation."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        activation: str,
        norm: str | None = None,
    ) -> None:
        super().__init__()
        self.proj = Linear(in_dim, out_dim)
        self.norm = make_norm(norm, out_dim) if norm is not None else None
        self.act = make_activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        if self.norm is not None:
            h = self.norm(h)
        return self.act(h)


class ResNetBlock(nn.Module):
    """Pre-norm or post-norm residual MLP block with explicit ResidualAdd."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        activation: str,
        norm: str,
        pre_norm: bool = True,
    ) -> None:
        super().__init__()
        self.pre_norm = pre_norm
        self.norm1 = make_norm(norm, dim) if pre_norm else None
        self.fc1 = Linear(dim, hidden_dim)
        self.act = make_activation(activation)
        self.fc2 = Linear(hidden_dim, dim)
        self.add = ResidualAdd()
        self.norm2 = make_norm(norm, dim) if not pre_norm else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pre_norm:
            h = self.norm1(x) if self.norm1 is not None else x
            h = self.fc1(h)
            h = self.act(h)
            h = self.fc2(h)
            return self.add(h, x)
        h = self.fc1(x)
        h = self.act(h)
        h = self.fc2(h)
        h = self.add(h, x)
        return self.norm2(h) if self.norm2 is not None else h


class SwiGLUResBlock(nn.Module):
    """Norm + SwiGLU + ResidualAdd block."""

    def __init__(self, dim: int, hidden_dim: int, norm: str, pre_norm: bool = True) -> None:
        super().__init__()
        self.pre_norm = pre_norm
        self.norm = make_norm(norm, dim)
        self.swiglu = SwiGLU(dim, hidden_dim, dim)
        self.add = ResidualAdd()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pre_norm:
            return self.add(self.swiglu(self.norm(x)), x)
        return self.norm(self.add(self.swiglu(x), x))


class FeatureTokenizerBlock(nn.Module):
    """Tabular Feature-Tokenizer-style mixing block using only clean primitives.

    Splits a flat embedding vector ``dim`` into ``num_tokens`` tokens of width
    ``token_dim``, applies token-wise channel mixing + residual, then mixes back.
    Uses ``unflatten``/``flatten`` so tracing and dynamic batch sizes are clean.
    """

    def __init__(
        self,
        dim: int,
        num_tokens: int,
        token_mlp_mult: float,
        activation: str,
        norm: str,
    ) -> None:
        super().__init__()
        if dim % num_tokens != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_tokens ({num_tokens})")
        self.num_tokens = num_tokens
        self.token_dim = dim // num_tokens
        hidden_tok = max(8, int(round(self.token_dim * token_mlp_mult)))

        # Per-token MLP mixing
        self.tok_norm = make_norm(norm, self.token_dim)
        self.tok_fc1 = Linear(self.token_dim, hidden_tok)
        self.tok_act = make_activation(activation)
        self.tok_fc2 = Linear(hidden_tok, self.token_dim)
        self.tok_add = ResidualAdd()

        # Cross-token global mixing
        self.mix_norm = make_norm(norm, dim)
        self.mix_fc1 = Linear(dim, dim)
        self.mix_act = make_activation(activation)
        self.mix_fc2 = Linear(dim, dim)
        self.mix_add = ResidualAdd()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.unflatten(-1, (self.num_tokens, self.token_dim))
        h = self.tok_fc2(self.tok_act(self.tok_fc1(self.tok_norm(t))))
        t = self.tok_add(h, t)
        flat = t.flatten(-2)
        m = self.mix_fc2(self.mix_act(self.mix_fc1(self.mix_norm(flat))))
        return self.mix_add(m, flat)


class BottleneckResBlock(nn.Module):
    """Low-rank bottleneck residual block: dim -> bottleneck_dim -> dim."""

    def __init__(
        self,
        dim: int,
        bottleneck_dim: int,
        activation: str,
        norm: str,
    ) -> None:
        super().__init__()
        self.norm = make_norm(norm, dim)
        self.down = Linear(dim, bottleneck_dim)
        self.act = make_activation(activation)
        self.up = Linear(bottleneck_dim, dim)
        self.add = ResidualAdd()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.up(self.act(self.down(self.norm(x))))
        return self.add(h, x)


class TabularArchModule(nn.Module):
    """Dynamic tabular child network instantiated from a JSON-serializable ArchSpec."""

    def __init__(self, spec: "ArchSpec", in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.arch_id = spec.arch_id
        self.family = spec.family
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)

        first_width = spec.widths[0]
        self.stem_linear = Linear(self.in_dim, first_width)
        self.stem_norm = make_norm(spec.stem_norm, first_width) if spec.stem_norm else None
        self.stem_act = make_activation(spec.activation)

        blocks: list[nn.Module] = []
        cur_dim = first_width
        for bcfg in spec.blocks:
            btype = bcfg["type"]
            target_dim = int(bcfg.get("dim", cur_dim))
            if btype in ("resnet", "swiglu", "feature_tokenizer", "bottleneck") and target_dim != cur_dim:
                blocks.append(Linear(cur_dim, target_dim))
                cur_dim = target_dim

            if btype == "mlp":
                blocks.append(
                    MLPBlock(
                        in_dim=cur_dim,
                        out_dim=target_dim,
                        activation=bcfg["activation"],
                        norm=bcfg.get("norm"),
                    )
                )
                cur_dim = target_dim
            elif btype == "resnet":
                blocks.append(
                    ResNetBlock(
                        dim=cur_dim,
                        hidden_dim=int(bcfg["hidden_dim"]),
                        activation=bcfg["activation"],
                        norm=bcfg["norm"],
                        pre_norm=bool(bcfg.get("pre_norm", True)),
                    )
                )
            elif btype == "swiglu":
                blocks.append(
                    SwiGLUResBlock(
                        dim=cur_dim,
                        hidden_dim=int(bcfg["hidden_dim"]),
                        norm=bcfg["norm"],
                        pre_norm=bool(bcfg.get("pre_norm", True)),
                    )
                )
            elif btype == "feature_tokenizer":
                blocks.append(
                    FeatureTokenizerBlock(
                        dim=cur_dim,
                        num_tokens=int(bcfg["num_tokens"]),
                        token_mlp_mult=float(bcfg["token_mlp_mult"]),
                        activation=bcfg["activation"],
                        norm=bcfg["norm"],
                    )
                )
            elif btype == "bottleneck":
                blocks.append(
                    BottleneckResBlock(
                        dim=cur_dim,
                        bottleneck_dim=int(bcfg["bottleneck_dim"]),
                        activation=bcfg["activation"],
                        norm=bcfg["norm"],
                    )
                )
            else:
                raise ValueError(f"Unknown block type: {btype!r}")

        self.blocks = nn.ModuleList(blocks)
        self.head_norm = make_norm(spec.head_norm, cur_dim) if spec.head_norm else None
        self.head = Linear(cur_dim, self.out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem_linear(x)
        if self.stem_norm is not None:
            h = self.stem_norm(h)
        h = self.stem_act(h)
        for block in self.blocks:
            h = block(h)
        if self.head_norm is not None:
            h = self.head_norm(h)
        return self.head(h)


# ---------------------------------------------------------------------------
# Spec & Zoo Generator
# ---------------------------------------------------------------------------


@dataclass
class ArchSpec:
    """JSON-serializable blueprint for a child tabular architecture."""

    arch_id: str
    family: str
    widths: list[int]
    activation: str
    stem_norm: str | None
    head_norm: str | None
    blocks: list[dict[str, Any]]
    default_in_dim: int
    default_out_dim: int
    num_params: int

    def signature(self) -> str:
        """Canonical structural signature for train/test deduplication."""
        payload = {
            "family": self.family,
            "widths": self.widths,
            "activation": self.activation,
            "stem_norm": self.stem_norm,
            "head_norm": self.head_norm,
            "blocks": self.blocks,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    def build(self, in_dim: int | None = None, out_dim: int | None = None) -> TabularArchModule:
        """Instantiate this architecture for arbitrary task (in_dim, out_dim)."""
        return TabularArchModule(
            spec=self,
            in_dim=self.default_in_dim if in_dim is None else in_dim,
            out_dim=self.default_out_dim if out_dim is None else out_dim,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ArchSpec":
        return cls(**data)


def count_parameters(module: nn.Module) -> int:
    """Return total number of trainable parameters in a module."""
    return sum(p.numel() for p in module.parameters())


def _pick_num_tokens(dim: int, rng: random.Random) -> int:
    candidates = [t for t in (2, 4, 8) if dim % t == 0 and dim // t >= 8]
    return rng.choice(candidates) if candidates else 2


def _sample_block(
    btype: str,
    dim: int,
    rng: random.Random,
    cfg: ArchZooConfig,
    default_act: str,
    default_norm: str,
) -> dict[str, Any]:
    if btype == "mlp":
        return {
            "type": "mlp",
            "dim": dim,
            "activation": rng.choice(cfg.allowed_activations) if rng.random() < 0.35 else default_act,
            "norm": rng.choice(cfg.allowed_norms) if rng.random() < 0.7 else None,
        }
    if btype == "resnet":
        mult = rng.choice([0.5, 0.75, 1.0, 1.25, 1.5, 2.0])
        hidden = max(16, min(128, int(round(dim * mult / 8.0)) * 8))
        return {
            "type": "resnet",
            "dim": dim,
            "hidden_dim": hidden,
            "activation": rng.choice(cfg.allowed_activations) if rng.random() < 0.3 else default_act,
            "norm": rng.choice(cfg.allowed_norms) if rng.random() < 0.3 else default_norm,
            "pre_norm": rng.random() < 0.75,
        }
    if btype == "swiglu":
        mult = rng.choice([0.5, 0.75, 1.0, 1.25, 1.5, 2.0])
        hidden = max(16, min(128, int(round(dim * mult / 8.0)) * 8))
        return {
            "type": "swiglu",
            "dim": dim,
            "hidden_dim": hidden,
            "norm": rng.choice(cfg.allowed_norms) if rng.random() < 0.3 else default_norm,
            "pre_norm": rng.random() < 0.8,
        }
    if btype == "feature_tokenizer":
        num_tokens = _pick_num_tokens(dim, rng)
        return {
            "type": "feature_tokenizer",
            "dim": dim,
            "num_tokens": num_tokens,
            "token_mlp_mult": rng.choice([1.0, 1.5, 2.0]),
            "activation": rng.choice(cfg.allowed_activations) if rng.random() < 0.3 else default_act,
            "norm": rng.choice(cfg.allowed_norms) if rng.random() < 0.3 else default_norm,
        }
    if btype == "bottleneck":
        ratio = rng.choice([0.25, 0.35, 0.5, 0.65])
        bdim = max(8, min(dim, int(round(dim * ratio / 4.0)) * 4))
        return {
            "type": "bottleneck",
            "dim": dim,
            "bottleneck_dim": bdim,
            "activation": rng.choice(cfg.allowed_activations) if rng.random() < 0.3 else default_act,
            "norm": rng.choice(cfg.allowed_norms) if rng.random() < 0.3 else default_norm,
        }
    raise ValueError(f"Unsupported block type: {btype!r}")


def _sample_candidate_spec(
    idx: int,
    family: str,
    rng: random.Random,
    cfg: ArchZooConfig,
) -> ArchSpec:
    # Choose number of blocks so total layer depth lies within [min_depth, max_depth]
    # Note: stem + head count toward network depth; blocks count 1..max_depth-1
    n_blocks = rng.randint(max(1, cfg.min_depth - 1), max(1, cfg.max_depth - 2))
    if family == "swiglu":
        n_blocks = min(n_blocks, 5)
    elif family == "feature_tokenizer":
        n_blocks = min(n_blocks, 4)

    base_width = rng.choice(cfg.allowed_widths)
    default_act = rng.choice(cfg.allowed_activations)
    default_norm = rng.choice(cfg.allowed_norms)
    stem_norm = default_norm if rng.random() < 0.65 else None
    head_norm = default_norm if rng.random() < 0.55 else None

    widths: list[int] = [base_width]
    blocks: list[dict[str, Any]] = []

    if family == "mlp":
        pattern = rng.choice(["uniform", "taper", "pyramid"])
        cur = base_width
        for b in range(n_blocks):
            if pattern == "taper":
                next_w = rng.choice([w for w in cfg.allowed_widths if w <= cur])
            elif pattern == "pyramid":
                if b < n_blocks // 2:
                    next_w = rng.choice([w for w in cfg.allowed_widths if w >= cur])
                else:
                    next_w = rng.choice([w for w in cfg.allowed_widths if w <= cur])
            else:
                next_w = cur if rng.random() < 0.55 else rng.choice(cfg.allowed_widths)
            cur = next_w
            blocks.append(_sample_block("mlp", cur, rng, cfg, default_act, default_norm))
    elif family == "resnet":
        cur = base_width
        for _ in range(n_blocks):
            if rng.random() < 0.25:
                cur = rng.choice(cfg.allowed_widths)
            blocks.append(_sample_block("resnet", cur, rng, cfg, default_act, default_norm))
    elif family == "swiglu":
        cur = base_width
        for _ in range(n_blocks):
            if rng.random() < 0.25:
                cur = rng.choice(cfg.allowed_widths)
            blocks.append(_sample_block("swiglu", cur, rng, cfg, default_act, default_norm))
    elif family == "feature_tokenizer":
        cur = max(32, base_width)
        widths[0] = cur
        for _ in range(n_blocks):
            blocks.append(
                _sample_block("feature_tokenizer", cur, rng, cfg, default_act, default_norm)
            )
    elif family == "bottleneck":
        cur = max(32, base_width)
        widths[0] = cur
        for _ in range(n_blocks):
            if rng.random() < 0.2:
                cur = rng.choice([w for w in cfg.allowed_widths if w >= 32])
            blocks.append(_sample_block("bottleneck", cur, rng, cfg, default_act, default_norm))
    elif family == "hybrid":
        choices = ("mlp", "resnet", "swiglu", "feature_tokenizer", "bottleneck")
        cur = max(32, base_width)
        widths[0] = cur
        for _ in range(n_blocks):
            bt = rng.choice(choices)
            if rng.random() < 0.3:
                allowed = [w for w in cfg.allowed_widths if w >= (32 if bt == "feature_tokenizer" else 16)]
                cur = rng.choice(allowed)
            blocks.append(_sample_block(bt, cur, rng, cfg, default_act, default_norm))
    else:
        raise ValueError(f"Unknown family: {family!r}")

    temp_spec = ArchSpec(
        arch_id=f"{family}_{idx:04d}",
        family=family,
        widths=widths,
        activation=default_act,
        stem_norm=stem_norm,
        head_norm=head_norm,
        blocks=blocks,
        default_in_dim=cfg.default_in_dim,
        default_out_dim=cfg.default_out_dim,
        num_params=0,
    )
    model = temp_spec.build()
    temp_spec.num_params = count_parameters(model)
    return temp_spec


@dataclass
class ArchZooSplit:
    """Deterministic train/test split of procedural architecture blueprints."""

    train: list[ArchSpec]
    test: list[ArchSpec]
    seed: int

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "seed": self.seed,
            "num_train": len(self.train),
            "num_test": len(self.test),
            "train": [s.to_dict() for s in self.train],
            "test": [s.to_dict() for s in self.test],
        }
        with out.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "ArchZooSplit":
        with Path(path).open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return cls(
            train=[ArchSpec.from_dict(d) for d in payload["train"]],
            test=[ArchSpec.from_dict(d) for d in payload["test"]],
            seed=int(payload["seed"]),
        )


def generate_arch_zoo(
    config: ArchZooConfig | None = None,
    save: bool = True,
) -> ArchZooSplit:
    """Generate a deduplicated, stratified zoo of 1,500+ valid architectures."""
    cfg = config or ArchZooConfig()
    rng = random.Random(cfg.seed)
    total_target = cfg.num_train_archs + cfg.num_test_archs

    # Keep families evenly represented across both train and test
    n_families = len(cfg.families)
    train_specs: list[ArchSpec] = []
    test_specs: list[ArchSpec] = []
    seen_sigs: set[str] = set()

    per_family_train = cfg.num_train_archs // n_families
    per_family_test = cfg.num_test_archs // n_families
    extra_train = cfg.num_train_archs - per_family_train * n_families
    extra_test = cfg.num_test_archs - per_family_test * n_families

    global_idx = 0
    for f_idx, family in enumerate(cfg.families):
        need_train = per_family_train + (1 if f_idx < extra_train else 0)
        need_test = per_family_test + (1 if f_idx < extra_test else 0)
        need_total = need_train + need_test

        collected: list[ArchSpec] = []
        attempts = 0
        max_attempts = need_total * 40
        while len(collected) < need_total and attempts < max_attempts:
            attempts += 1
            spec = _sample_candidate_spec(global_idx, family, rng, cfg)
            if not (cfg.min_params <= spec.num_params <= cfg.max_params):
                continue
            sig = spec.signature()
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            spec.arch_id = f"{family}_{global_idx:04d}"
            global_idx += 1
            collected.append(spec)

        if len(collected) < need_total:
            raise RuntimeError(
                f"Could only generate {len(collected)}/{need_total} unique valid "
                f"architectures for family {family!r} after {attempts} attempts."
            )

        rng.shuffle(collected)
        test_specs.extend(collected[:need_test])
        train_specs.extend(collected[need_test:])

    rng.shuffle(train_specs)
    rng.shuffle(test_specs)

    assert len(train_specs) + len(test_specs) == total_target
    split = ArchZooSplit(train=train_specs, test=test_specs, seed=cfg.seed)
    if save:
        split.save(cfg.split_path)
    return split
