#!/usr/bin/env python3
"""Compare llama.cpp's last-prompt-token logits with an FP64 NumPy forward.

Usage: check.py MODEL_DIR LOGITS.f32 [--prompt 128] [--generated ID,ID,...]

LOGITS.f32 is the raw little-endian f32 file written by `bench --dump-logits`.
The forward is the one in tools/reference_oracle.py (same math, adapted to load
the artifact's safetensors with numpy). With --generated, the greedy continuation
is also computed by the oracle and compared token by token.
"""

import argparse
import json
import struct
from pathlib import Path

import numpy as np


def load_weights(model_dir):
    path = Path(model_dir) / "model.safetensors"
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        blob = f.read()
    out = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        a, b = meta["data_offsets"]
        out[name] = np.frombuffer(blob[a:b], dtype="<f4").reshape(meta["shape"]).astype(np.float64)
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
    x = weights["token_embedding.weight"][tokens].copy()
    length = len(tokens)
    heads = config["num_heads"]
    dimension = config["hidden_size"] // heads
    for layer in range(config["num_layers"]):
        prefix = f"layers.{layer}."
        w = lambda name: weights[prefix + name + ".weight"]  # noqa: E731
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
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("logits")
    ap.add_argument("--prompt", type=int, default=128)
    ap.add_argument("--generated", default="", help="comma-separated ids from the bench JSON")
    args = ap.parse_args()

    config = json.loads((Path(args.model_dir) / "config.json").read_text())
    weights = load_weights(args.model_dir)
    vocab = config["vocab_size"]
    tokens = [(i * 7 + 1) % vocab for i in range(args.prompt)]
    ref = forward(config, weights, tokens, list(range(args.prompt)))[-1]
    got = np.fromfile(args.logits, dtype="<f4").astype(np.float64)
    assert got.shape == (vocab,), f"expected {vocab} logits, got {got.shape}"

    err = np.abs(got - ref)
    top2 = np.sort(ref)[-2:]
    result = {
        "max_abs_err": float(err.max()),
        "mean_abs_err": float(err.mean()),
        "max_rel_err_vs_max_abs_logit": float(err.max() / np.abs(ref).max()),
        "ref_logit_absmax": float(np.abs(ref).max()),
        "argmax_ref": int(np.argmax(ref)),
        "argmax_llamacpp": int(np.argmax(got)),
        "argmax_match": bool(np.argmax(ref) == np.argmax(got)),
        "ref_top2_gap": float(top2[1] - top2[0]),
    }

    if args.generated:
        gen = [int(t) for t in args.generated.split(",") if t.strip()]
        seq, gaps, oracle = list(tokens), [], []
        for _ in range(len(gen)):
            logits = forward(config, weights, seq, list(range(len(seq))))[-1]
            s = np.sort(logits)
            gaps.append(float(s[-1] - s[-2]))
            nxt = int(np.argmax(logits))
            oracle.append(nxt)
            seq.append(nxt)
        first_diff = next((i for i, (a, b) in enumerate(zip(gen, oracle)) if a != b), None)
        result["generated_match_count"] = len(gen) if first_diff is None else first_diff
        result["generated_compared"] = len(gen)
        if first_diff is not None:
            result["first_mismatch"] = {"index": first_diff, "llamacpp": gen[first_diff], "oracle": oracle[first_diff],
                                        "oracle_top2_gap": gaps[first_diff]}
        result["min_oracle_top2_gap"] = min(gaps)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
