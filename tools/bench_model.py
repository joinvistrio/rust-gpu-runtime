#!/usr/bin/env python3
"""Generate deterministic synthetic tiny_decoder artifacts for benchmarking.

Development tool only. Weights are seeded random F32 values scaled so that
activations stay in a realistic range; they are not a trained model. The
artifact layout matches the repository loader (sorted names, exact coverage,
sidecar SHA-256) so the same files feed this runtime and the competitor
harnesses in benchmarks/compare.

Usage: bench_model.py {s|m} DESTINATION
"""

import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

CONFIGS = {
    # Small: fast to evaluate with the FP64 reference; used for numerics gates.
    "s": dict(vocab_size=4096, hidden_size=256, intermediate_size=704, num_layers=4, num_heads=8),
    # Medium: the competitive benchmark workload (~122M params, ~488 MB F32),
    # sized to stay under the loader's 512 MiB artifact limit.
    "m": dict(vocab_size=16384, hidden_size=1024, intermediate_size=2816, num_layers=7, num_heads=16),
}


def shapes(c):
    h, i = c["hidden_size"], c["intermediate_size"]
    s = {
        "token_embedding.weight": (c["vocab_size"], h),
        "final_norm.weight": (h,),
        "lm_head.weight": (c["vocab_size"], h),
    }
    for layer in range(c["num_layers"]):
        for name in ("attention_norm", "ffn_norm"):
            s[f"layers.{layer}.{name}.weight"] = (h,)
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            s[f"layers.{layer}.{name}.weight"] = (h, h)
        for name in ("gate_proj", "up_proj"):
            s[f"layers.{layer}.{name}.weight"] = (i, h)
        s[f"layers.{layer}.down_proj.weight"] = (h, i)
    return s


def generate(kind, destination):
    base = CONFIGS[kind]
    config = {
        "schema_version": 1,
        "architecture": "tiny_decoder",
        **base,
        "max_sequence_length": 512,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
    }
    rng = np.random.default_rng(20261221 + ord(kind))
    destination.mkdir(parents=True, exist_ok=True)
    metadata, chunks, offset = {}, [], 0
    for name, shape in sorted(shapes(config).items()):
        if "norm.weight" in name:
            values = 1.0 + 0.1 * rng.standard_normal(shape)
        elif name == "token_embedding.weight":
            values = rng.standard_normal(shape)
        else:
            fan_in = shape[1]
            values = rng.standard_normal(shape) / np.sqrt(fan_in)
        raw = values.astype("<f4").tobytes()
        metadata[name] = {"dtype": "F32", "shape": list(shape), "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    header = json.dumps(metadata, separators=(",", ":")).encode()
    header += b" " * ((-len(header)) % 8)
    digest = hashlib.sha256()
    path = destination / "model.safetensors"
    with path.open("wb") as f:
        for part in [struct.pack("<Q", len(header)), header, *chunks]:
            f.write(part)
            digest.update(part)
    (destination / "model.sha256").write_text(digest.hexdigest() + "\n")
    (destination / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    params = sum(int(np.prod(s)) for s in shapes(config).values())
    print(f"{kind}: {params:,} params, {path.stat().st_size:,} bytes at {destination}")


if __name__ == "__main__":
    generate(sys.argv[1], Path(sys.argv[2]))
