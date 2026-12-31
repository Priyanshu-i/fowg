"""INT8 / INT4 per-channel symmetric quantization + gzip export utility.

Compresses any MetaNN birthed child parameter dict ``W_final`` to measure exact
deployment footprint (in KB) and post-quantization retention:
- 2D weights ``(out_dim, in_dim)``:
    - INT8: per-output-channel symmetric quantization in [-127, 127] (1 byte/param)
    - INT4: per-output-channel symmetric quantization in [-7, 7], bit-packed
            2 values per uint8 byte (0.5 byte/param before gzip)
- 1D parameters (biases, LayerNorm/RMSNorm scales): stored in FP16 for precision.
- Entire packed bundle serialized cleanly with gzip compression.
"""

from __future__ import annotations

import gzip
import io
import json
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call


def _quantize_2d_int8(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-output-channel symmetric INT8 quantization."""
    max_abs = np.max(np.abs(w), axis=1, keepdims=True)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float16)
    inv_s = 1.0 / np.maximum(scales.astype(np.float32), 1e-8)
    q = np.clip(np.rint(w * inv_s), -127, 127).astype(np.int8)
    return q, scales.squeeze(1)


def _dequantize_2d_int8(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return q.astype(np.float32) * scales.astype(np.float32)[:, None]


def _quantize_2d_int4_packed(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Per-output-channel symmetric INT4 quantization with true 2-per-byte packing."""
    orig_shape = (int(w.shape[0]), int(w.shape[1]))
    max_abs = np.max(np.abs(w), axis=1, keepdims=True)
    scales = np.where(max_abs > 1e-8, max_abs / 7.0, 1.0).astype(np.float16)
    inv_s = 1.0 / np.maximum(scales.astype(np.float32), 1e-8)
    # Shift signed [-7, 7] to unsigned nibble [1, 15] (value + 8 in [0, 15])
    q_u = np.clip(np.rint(w * inv_s) + 8.0, 0, 15).astype(np.uint8).reshape(-1)
    if q_u.size % 2 == 1:
        q_u = np.concatenate([q_u, np.array([8], dtype=np.uint8)])
    packed = (q_u[0::2] << 4) | (q_u[1::2] & 0x0F)
    return packed, scales.squeeze(1), orig_shape


def _dequantize_2d_int4_packed(
    packed: np.ndarray, scales: np.ndarray, orig_shape: tuple[int, int]
) -> np.ndarray:
    n_elems = orig_shape[0] * orig_shape[1]
    high = (packed >> 4) & 0x0F
    low = packed & 0x0F
    unpacked = np.empty(packed.size * 2, dtype=np.uint8)
    unpacked[0::2] = high
    unpacked[1::2] = low
    signed = unpacked[:n_elems].astype(np.float32) - 8.0
    return signed.reshape(orig_shape) * scales.astype(np.float32)[:, None]


def pack_weights(
    weights: dict[str, torch.Tensor],
    bits: int = 8,
    gzip_level: int = 9,
) -> tuple[bytes, dict[str, Any]]:
    """Quantize (``bits`` in ``{32, 16, 8, 4}``) and gzip-compress a weight dictionary."""
    if bits not in (32, 16, 8, 4):
        raise ValueError(f"Unsupported bit width: {bits} (expected 32, 16, 8, or 4)")

    manifest: list[dict[str, Any]] = []
    blob_parts: list[bytes] = []
    num_params = 0

    for name in sorted(weights.keys()):
        t = weights[name].detach().float().cpu().contiguous()
        arr = t.numpy()
        num_params += int(arr.size)
        shape = [int(s) for s in arr.shape]

        if bits == 32:
            raw = arr.astype(np.float32).tobytes()
            manifest.append({"name": name, "kind": "fp32", "shape": shape, "nbytes": len(raw)})
            blob_parts.append(raw)
        elif bits == 16:
            raw = arr.astype(np.float16).tobytes()
            manifest.append({"name": name, "kind": "fp16", "shape": shape, "nbytes": len(raw)})
            blob_parts.append(raw)
        elif arr.ndim == 2 and bits == 8:
            q, scales = _quantize_2d_int8(arr)
            qb, sb = q.tobytes(), scales.tobytes()
            manifest.append(
                {
                    "name": name,
                    "kind": "int8_2d",
                    "shape": shape,
                    "qbytes": len(qb),
                    "sbytes": len(sb),
                }
            )
            blob_parts.extend([qb, sb])
        elif arr.ndim == 2 and bits == 4:
            packed, scales, orig_shape = _quantize_2d_int4_packed(arr)
            pb, sb = packed.tobytes(), scales.tobytes()
            manifest.append(
                {
                    "name": name,
                    "kind": "int4_2d",
                    "shape": list(orig_shape),
                    "pbytes": len(pb),
                    "sbytes": len(sb),
                }
            )
            blob_parts.extend([pb, sb])
        else:
            # 1D biases / norm scales kept in FP16
            raw = arr.astype(np.float16).tobytes()
            manifest.append({"name": name, "kind": "fp16", "shape": shape, "nbytes": len(raw)})
            blob_parts.append(raw)

    header = json.dumps({"bits": bits, "tensors": manifest}, separators=(",", ":")).encode("utf-8")
    header_len = len(header).to_bytes(4, byteorder="little", signed=False)
    raw_payload = header_len + header + b"".join(blob_parts)

    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=gzip_level, mtime=0) as gz:
        gz.write(raw_payload)
    gz_bytes = buf.getvalue()

    fp32_bytes = num_params * 4
    stats = {
        "bits": bits,
        "num_params": num_params,
        "fp32_raw_kb": fp32_bytes / 1024.0,
        "quant_raw_kb": len(raw_payload) / 1024.0,
        "compressed_bytes": len(gz_bytes),
        "compressed_kb": len(gz_bytes) / 1024.0,
        "compression_ratio_vs_fp32": fp32_bytes / max(len(gz_bytes), 1),
        "bits_per_param_compressed": (len(gz_bytes) * 8.0) / max(num_params, 1),
    }
    return gz_bytes, stats


def unpack_weights(
    gz_bytes: bytes,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Decompress and dequantize a packed child model bundle back to a PyTorch state dict."""
    raw_payload = gzip.decompress(gz_bytes)
    header_len = int.from_bytes(raw_payload[:4], byteorder="little", signed=False)
    header = json.loads(raw_payload[4 : 4 + header_len].decode("utf-8"))
    offset = 4 + header_len

    out: dict[str, torch.Tensor] = {}
    for entry in header["tensors"]:
        name = entry["name"]
        kind = entry["kind"]
        shape = tuple(entry["shape"])

        if kind == "fp32":
            nb = entry["nbytes"]
            arr = np.frombuffer(raw_payload, dtype=np.float32, count=nb // 4, offset=offset).reshape(shape).copy()
            offset += nb
        elif kind == "fp16":
            nb = entry["nbytes"]
            arr = (
                np.frombuffer(raw_payload, dtype=np.float16, count=nb // 2, offset=offset)
                .astype(np.float32)
                .reshape(shape)
                .copy()
            )
            offset += nb
        elif kind == "int8_2d":
            qb, sb = entry["qbytes"], entry["sbytes"]
            q = np.frombuffer(raw_payload, dtype=np.int8, count=qb, offset=offset).reshape(shape)
            offset += qb
            s = np.frombuffer(raw_payload, dtype=np.float16, count=sb // 2, offset=offset)
            offset += sb
            arr = _dequantize_2d_int8(q, s)
        elif kind == "int4_2d":
            pb, sb = entry["pbytes"], entry["sbytes"]
            packed = np.frombuffer(raw_payload, dtype=np.uint8, count=pb, offset=offset)
            offset += pb
            s = np.frombuffer(raw_payload, dtype=np.float16, count=sb // 2, offset=offset)
            offset += sb
            arr = _dequantize_2d_int4_packed(packed, s, shape)  # type: ignore[arg-type]
        else:
            raise ValueError(f"Unknown packed tensor kind: {kind!r}")

        out[name] = torch.from_numpy(arr).to(device=device, dtype=dtype)
    return out


def quantize_dequantize(
    weights: dict[str, torch.Tensor],
    bits: int = 8,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Round-trip quantize + gzip compress + decompress weights and return stats."""
    sample = next(iter(weights.values()))
    dev = sample.device if device is None else device
    dt = sample.dtype if dtype is None else dtype
    gz_bytes, stats = pack_weights(weights, bits=bits)
    reconstructed = unpack_weights(gz_bytes, device=dev, dtype=dt)
    return reconstructed, stats


@torch.no_grad()
def _score_predictions(
    logits: torch.Tensor,
    y_true: torch.Tensor,
    target_type: str,
) -> dict[str, float]:
    yh = logits.detach().float().cpu()
    if target_type == "regression":
        yt = y_true.detach().float().cpu()
        if yt.ndim == 1:
            yt = yt.unsqueeze(-1)
        mse = float(F.mse_loss(yh, yt).item())
        return {"rmse": float(np.sqrt(max(mse, 0.0))), "loss": float(F.smooth_l1_loss(yh, yt).item())}
    if target_type == "binary":
        yt = y_true.detach().float().cpu()
        if yt.ndim == 1:
            yt = yt.unsqueeze(-1)
        loss = float(F.binary_cross_entropy_with_logits(yh, yt).item())
        probs = torch.sigmoid(yh).numpy().ravel()
        y_np = yt.numpy().ravel()
        acc = float(np.mean((probs > 0.5) == (y_np > 0.5)))
        out = {"acc": acc, "loss": loss}
        try:
            from sklearn.metrics import roc_auc_score

            if len(np.unique(y_np)) == 2:
                out["auc"] = float(roc_auc_score(y_np, probs))
        except Exception:
            pass
        return out
    yt = y_true.detach().long().cpu()
    loss = float(F.cross_entropy(yh, yt).item())
    probs = F.softmax(yh, dim=-1).numpy()
    y_np = yt.numpy()
    acc = float(np.mean(np.argmax(probs, axis=-1) == y_np))
    out = {"acc": acc, "loss": loss}
    try:
        from sklearn.metrics import roc_auc_score

        if len(np.unique(y_np)) >= 2:
            out["auc"] = float(roc_auc_score(y_np, probs, multi_class="ovr", average="macro"))
    except Exception:
        pass
    return out


@torch.no_grad()
def evaluate_quantization_retention(
    child_module: nn.Module,
    weights: dict[str, torch.Tensor],
    x_query: torch.Tensor,
    y_query: torch.Tensor,
    target_type: str = "regression",
) -> dict[str, Any]:
    """Compare FP32 vs FP16 vs INT8 vs INT4 compressed size (KB) and metric retention."""
    sample = next(iter(weights.values()))
    device = sample.device
    x_q = x_query.to(device=device)
    report: dict[str, Any] = {}
    for bits in (32, 16, 8, 4):
        w_q, stats = quantize_dequantize(weights, bits=bits, device=device, dtype=torch.float32)
        logits = functional_call(child_module, w_q, (x_q.float(),))
        scores = _score_predictions(logits, y_query, target_type)
        report[f"bits_{bits}"] = {**stats, **scores}
    return report
