#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""How fast this GPU runs only the model's matrix products, through PyTorch's cuBLAS.

Usage: gpu_ceiling.py CONFIG.json

Prints one JSON object. `prefill` and `decode` are tokens per second if the F32 weight
products were the whole model (one synchronize per pass, lm_head on the last token only).
They bound a cuBLAS implementation, not a hand-written kernel. The other fields feed
the plan for our own CUDA code. Uses the PyTorch that Colab already has.
"""

import json
import sys
import time

import torch

PROMPT = 128


def best_ms(fn, repeat):
    """Fastest of `repeat` synchronized runs, in milliseconds (after three warm-up runs)."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t0) * 1e3)
    return best


def main():
    with open(sys.argv[1]) as f:
        c = json.load(f)
    h, i, v = c["hidden_size"], c["intermediate_size"], c["vocab_size"]
    dev = torch.device("cuda")
    layers = [[torch.randn(rows, cols, device=dev) for rows, cols in [(h, h)] * 4 + [(i, h)] * 2 + [(h, i)]]
              for _ in range(c["num_layers"])]
    lm_head = torch.randn(v, h, device=dev)

    def matmuls(tokens):
        x = {n: torch.randn(n, tokens, device=dev) for n in (h, i)}
        last = torch.randn(h, 1, device=dev)

        def go():
            for layer in layers:
                for w in layer:
                    torch.mm(w, x[w.shape[1]])
            torch.mm(lm_head, last)
        return go

    big = torch.ones(100_000_000, device=dev)
    one = torch.ones(1, device=dev)

    def launches():
        for _ in range(1000):
            one.add_(0.0)

    row = torch.ones(v, device=dev)
    rows = torch.ones(PROMPT, v, device=dev)
    out = {
        "prefill": PROMPT / best_ms(matmuls(PROMPT), 30) * 1e3,
        "decode": 1e3 / best_ms(matmuls(1), 100),
        "leitura_GBs": big.numel() * 4 / best_ms(big.sum, 20) / 1e6,
        "lancamento_us": best_ms(launches, 5),  # 1000 launches: ms total = us each
        "logits_1_ms": best_ms(row.cpu, 50),
        "logits_128_ms": best_ms(rows.cpu, 20),
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
