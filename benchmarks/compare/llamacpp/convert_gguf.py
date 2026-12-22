#!/usr/bin/env python3
"""Convert a tiny_decoder artifact (config.json + model.safetensors) to GGUF F32.

Development tool for the llama.cpp competitor harness (see ../PROTOCOL.md).

The artifact is a Llama-style MHA decoder whose RoPE rotates adjacent pairs
(2j, 2j+1). That is llama.cpp's native "normal" rope for the "llama"
architecture, so Q/K are written unpermuted (the HF converter permutes only
because HF checkpoints use the NEOX half-split layout). check.py verifies this
numerically against an FP64 forward.

There is no real tokenizer: tokenizer.ggml.model = "none" plus llama.vocab_size
makes llama.cpp create vocab_size dummy tokens, which is enough to feed ids.

Usage: convert_gguf.py MODEL_DIR OUT.gguf
Uses the gguf package from llama.cpp's gguf-py when available
(LLAMA_CPP_DIR, default /home/claude/competitors/llama.cpp), else pip's gguf.
"""

import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

LLAMA_CPP_DIR = Path(os.environ.get("LLAMA_CPP_DIR", "/home/claude/competitors/llama.cpp"))
if (LLAMA_CPP_DIR / "gguf-py").is_dir():
    sys.path.insert(0, str(LLAMA_CPP_DIR / "gguf-py"))
import gguf  # noqa: E402


def load_safetensors(path):
    """Return {name: float32 ndarray} (memory-mapped, row-major as stored)."""
    with open(path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))
    base = 8 + header_len
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    tensors = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if meta["dtype"] != "F32":
            raise ValueError(f"{name}: unsupported dtype {meta['dtype']}")
        start, end = meta["data_offsets"]
        tensors[name] = raw[base + start : base + end].view("<f4").reshape(meta["shape"])
    return tensors


def name_map(num_layers):
    m = {
        "token_embedding.weight": "token_embd.weight",
        "final_norm.weight": "output_norm.weight",
        "lm_head.weight": "output.weight",
    }
    per_layer = {
        "attention_norm": "attn_norm",
        "q_proj": "attn_q",
        "k_proj": "attn_k",
        "v_proj": "attn_v",
        "o_proj": "attn_output",
        "ffn_norm": "ffn_norm",
        "gate_proj": "ffn_gate",
        "up_proj": "ffn_up",
        "down_proj": "ffn_down",
    }
    for layer in range(num_layers):
        for src, dst in per_layer.items():
            m[f"layers.{layer}.{src}.weight"] = f"blk.{layer}.{dst}.weight"
    return m


def convert(model_dir, out_path):
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text())
    if config.get("architecture") != "tiny_decoder":
        raise ValueError(f"unsupported architecture {config.get('architecture')}")
    tensors = load_safetensors(model_dir / "model.safetensors")
    mapping = name_map(config["num_layers"])
    if set(tensors) != set(mapping):
        raise ValueError(f"tensor set mismatch: extra={set(tensors) - set(mapping)} missing={set(mapping) - set(tensors)}")

    hidden = config["hidden_size"]
    heads = config["num_heads"]
    head_dim = hidden // heads

    arch = "llama"
    w = gguf.GGUFWriter(str(out_path), arch)
    w.add_name(f"tiny_decoder-{model_dir.name}")
    w.add_file_type(gguf.LlamaFileType.ALL_F32)
    w.add_vocab_size(config["vocab_size"])
    w.add_context_length(config["max_sequence_length"])
    w.add_embedding_length(hidden)
    w.add_feed_forward_length(config["intermediate_size"])
    w.add_block_count(config["num_layers"])
    w.add_head_count(heads)
    w.add_head_count_kv(heads)
    w.add_key_length(head_dim)
    w.add_value_length(head_dim)
    w.add_rope_dimension_count(head_dim)
    w.add_rope_freq_base(float(config["rope_theta"]))
    w.add_layer_norm_rms_eps(float(config["rms_norm_eps"]))
    # No tokenizer: llama.cpp makes vocab_size dummy tokens from llama.vocab_size.
    w.add_tokenizer_model("none")

    for src in sorted(mapping, key=lambda n: mapping[n]):
        # Row-major (out, in) numpy arrays become ggml ne = [in, out], as llama.cpp expects.
        w.add_tensor(mapping[src], np.ascontiguousarray(tensors[src], dtype=np.float32))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path}: {len(mapping)} tensors, vocab={config['vocab_size']} hidden={hidden} "
          f"layers={config['num_layers']} heads={heads} head_dim={head_dim}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    convert(sys.argv[1], sys.argv[2])
