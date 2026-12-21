#!/usr/bin/env python3
"""Check candle-bench logits against an FP64 NumPy forward (tools/reference_oracle.py math).

Usage: check.py MODEL_DIR LOGITS_FILE [GENERATED_JSON]
  LOGITS_FILE: raw little-endian f32 written by `candle-bench --dump-logits`.
  GENERATED_JSON: optional file holding the harness JSON; its first generated
  tokens are compared with the oracle's greedy continuation (cheap: a few steps).
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np


def load_safetensors(path):
    raw = Path(path).read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + n])
    base = 8 + n
    out = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        assert meta["dtype"] == "F32", meta
        a, b = meta["data_offsets"]
        out[name] = np.frombuffer(raw, dtype="<f4", count=(b - a) // 4, offset=base + a).reshape(meta["shape"]).astype(np.float64)
    return out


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
    # Verbatim math of tools/reference_oracle.py:forward.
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


def main():
    model = Path(sys.argv[1])
    config = json.loads((model / "config.json").read_text())
    weights = load_safetensors(model / "model.safetensors")
    vocab = config["vocab_size"]
    tokens = [(i * 7 + 1) % vocab for i in range(128)]
    ref = forward(config, weights, tokens, list(range(128)))[-1]
    got = np.fromfile(sys.argv[2], dtype="<f4").astype(np.float64)
    assert got.shape == ref.shape, (got.shape, ref.shape)
    err = np.abs(got - ref)
    top2 = np.sort(ref)[-2:]
    print(f"max_abs_logit_error {err.max():.3e}  mean_abs {err.mean():.3e}  max|ref| {np.abs(ref).max():.3f}")
    print(f"argmax candle {int(np.argmax(got))} oracle {int(np.argmax(ref))} match {int(np.argmax(got)) == int(np.argmax(ref))}  oracle top2 gap {top2[1]-top2[0]:.4f}")
    if len(sys.argv) > 3:
        gen = json.loads(Path(sys.argv[3]).read_text())["generated"]
        seq = list(tokens)
        steps = min(8, len(gen))
        oracle_gen, gaps = [], []
        for _ in range(steps):
            logits = forward(config, weights, seq, list(range(len(seq))))[-1]
            s = np.sort(logits)
            gaps.append(s[-1] - s[-2])
            nxt = int(np.argmax(logits))
            oracle_gen.append(nxt)
            seq.append(nxt)
        print(f"greedy first {steps}: candle {gen[:steps]} oracle {oracle_gen} match {gen[:steps] == oracle_gen}")
        print("oracle top2 gaps", [round(float(g), 4) for g in gaps])


if __name__ == "__main__":
    main()
