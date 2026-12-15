#!/usr/bin/env python3
"""Generate an independent FP64 NumPy oracle for a tiny causal decoder.

Development tool only; not linked into the Rust runtime. Stored weights are F32,
and the oracle casts those exact rounded values to F64 for evaluation.
"""

import hashlib
import json
from pathlib import Path
import struct

import numpy as np


def rms_norm(x, weight, epsilon):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + epsilon) * weight


def rope(x, positions, theta):
    dimension = x.shape[-1]
    inverse = theta ** (-np.arange(0, dimension, 2, dtype=np.float64) / dimension)
    angle = np.asarray(positions)[:, None, None] * inverse[None, None, :]
    even, odd = x[..., 0::2], x[..., 1::2]
    result = np.empty_like(x)
    result[..., 0::2] = even * np.cos(angle) - odd * np.sin(angle)
    result[..., 1::2] = even * np.sin(angle) + odd * np.cos(angle)
    return result


def forward(config, weights, tokens, positions):
    x = weights["token_embedding.weight"][tokens].copy()
    length = len(tokens)
    heads = config["num_heads"]
    dimension = config["hidden_size"] // heads
    for layer in range(config["num_layers"]):
        prefix = f"layers.{layer}."
        w = lambda name: weights[prefix + name + ".weight"]
        normalized = rms_norm(x, w("attention_norm"), config["rms_norm_eps"])
        q = (normalized @ w("q_proj").T).reshape(length, heads, dimension)
        k = (normalized @ w("k_proj").T).reshape(length, heads, dimension)
        v = (normalized @ w("v_proj").T).reshape(length, heads, dimension)
        q = rope(q, positions, config["rope_theta"])
        k = rope(k, positions, config["rope_theta"])
        scores = np.einsum("thd,shd->hts", q, k) / np.sqrt(dimension)
        scores = np.where(np.tril(np.ones((length, length), dtype=bool)), scores, -np.inf)
        probabilities = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        attention = np.einsum("hts,shd->thd", probabilities, v).reshape(length, -1)
        x += attention @ w("o_proj").T
        normalized = rms_norm(x, w("ffn_norm"), config["rms_norm_eps"])
        gate = normalized @ w("gate_proj").T
        up = normalized @ w("up_proj").T
        x += (gate / (1 + np.exp(-gate)) * up) @ w("down_proj").T
    x = rms_norm(x, weights["final_norm.weight"], config["rms_norm_eps"])
    return x @ weights["lm_head.weight"].T


def generate(destination):
    destination.mkdir(parents=True, exist_ok=True)
    config = {
        "schema_version": 1,
        "architecture": "tiny_decoder",
        "vocab_size": 8,
        "hidden_size": 8,
        "intermediate_size": 12,
        "num_layers": 2,
        "num_heads": 2,
        "max_sequence_length": 32,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
    }
    shapes = {"token_embedding.weight": (8, 8), "final_norm.weight": (8,), "lm_head.weight": (8, 8)}
    for layer in range(2):
        for name in ("attention_norm", "ffn_norm"):
            shapes[f"layers.{layer}.{name}.weight"] = (8,)
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            shapes[f"layers.{layer}.{name}.weight"] = (8, 8)
        for name in ("gate_proj", "up_proj"):
            shapes[f"layers.{layer}.{name}.weight"] = (12, 8)
        shapes[f"layers.{layer}.down_proj.weight"] = (8, 12)
    weights, metadata, payload = {}, {}, bytearray()
    for index, (name, shape) in enumerate(sorted(shapes.items())):
        values = np.sin(np.arange(np.prod(shape), dtype=np.float64) * 0.31 + index * 0.7) * 0.17
        if "norm.weight" in name:
            values += 1.0
        stored = values.astype("<f4").reshape(shape)
        raw = stored.tobytes()
        metadata[name] = {"dtype": "F32", "shape": list(shape), "data_offsets": [len(payload), len(payload) + len(raw)]}
        payload.extend(raw)
        weights[name] = stored.astype(np.float64)
    header = json.dumps(metadata, separators=(",", ":")).encode()
    header += b" " * ((-len(header)) % 8)
    artifact = struct.pack("<Q", len(header)) + header + payload
    (destination / "model.safetensors").write_bytes(artifact)
    (destination / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    cases = []
    for tokens, positions in [([1], [0]), ([1, 3, 2, 1], [0, 1, 2, 3]), ([7, 0, 5], [4, 5, 6])]:
        cases.append({"token_ids": tokens, "positions": positions, "logits": forward(config, weights, tokens, positions).tolist()})
    (destination / "oracle.json").write_text(json.dumps({"oracle": "independent NumPy FP64, F32-stored weights", "atol": 2e-6, "rtol": 2e-5, "cases": cases}, indent=2) + "\n")
    (destination / "model.sha256").write_text(hashlib.sha256(artifact).hexdigest() + "\n")
    assert all(np.isfinite(case["logits"]).all() for case in cases)
    # The prefix output must be independent of tokens added after it.
    np.testing.assert_allclose(forward(config, weights, [1, 3], [0, 1]), forward(config, weights, [1, 3, 7], [0, 1, 2])[:2], atol=1e-14)
    print(f"Generated {len(weights)} tensors and {len(cases)} FP64 oracle cases at {destination}")


if __name__ == "__main__":
    generate(Path(__file__).resolve().parents[1] / "tests/fixtures/oracle_decoder")
