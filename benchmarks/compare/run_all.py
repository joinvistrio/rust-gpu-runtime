#!/usr/bin/env python3
"""Run every engine configuration interleaved and summarize (see PROTOCOL.md).

Engines run one at a time, in rounds, so that slow drift in machine load hits
all of them alike. Each run is a full protocol invocation (1 warmup + 5 reps);
the score per configuration is the median of its per-run medians. The order within
the rounds is a seeded, randomized Williams design (see `round_orders`), recorded in
the output JSON under "order".

Usage: run_all.py --model DIR --gguf FILE --rounds 3 --out results.json
Binary locations default to the paths used by the harness READMEs and can be
overridden with --ours / --llama / --candle-default / --candle-mkl. Configurations
named "runtime-fast ..." are variants of ours for A/B purposes, never competitors;
--ours-old BINARY adds "runtime-fast r3", an older binary of ours, to the same rounds.
"""

import argparse
import json
import os
import random
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


# OpenMP thread pinning (a standard llama.cpp/libgomp tuning knob).
BIND = {"OMP_PROC_BIND": "close", "OMP_PLACES": "cores"}
ACTIVE = {"OMP_WAIT_POLICY": "ACTIVE"}
# Intel OpenMP runtime for both ggml's threadpool and MKL (libiomp5 provides the GOMP_* entry
# points), in place of libgomp; round-2 screening variant.
IOMP = {"LD_PRELOAD": "/home/claude/competitors/mkl/root/intel_openmp-2024.2.3.data/data/lib/libiomp5.so"}

# Transparent hugepages for malloc'd memory (glibc >= 2.35 calls madvise(MADV_HUGEPAGE)), the same
# page size our runtime asks for. For llama.cpp it covers the weights only with --load-mode none.
THP = {"GLIBC_TUNABLES": "glibc.malloc.hugetlb=1"}
# candle keeps its own spinning barrier pool for elementwise ops beside MKL's OpenMP threads; with 4
# threads in each, the two pools fight for the 4 cores during prefill. MKL and rayon keep 4 threads.
POOL1 = {"CANDLE_NUM_THREADS": "1"}


def tier(name):
    """Accuracy tier (benchmarks/compare/accuracy.py): a 16-bit K/V path (F16 cache or llama.cpp
    CPU flash attention, which casts K/V to F16) can only pass tier f16kv."""
    return "f16kv" if ("kv=f16" in name or "fa=on" in name) else "f32"


def round_orders(names, rounds, seed):
    """One order of `names` per round: a Williams design with random labels and row order.

    Every block of n = len(names) rounds is a Latin square (each configuration sits in each
    slot once), and over n rounds (n even) or 2n rounds (n odd) each configuration directly
    follows every other one equally often. A rotation has the first property but not the
    second: there each configuration always follows the same neighbour, so any carry-over
    (caches, page cache, frequency, heat) lands on one fixed victim. Labels are drawn again
    for each full design; the same (names, rounds, seed) always gives the same orders.
    """
    n, rng, orders = len(names), random.Random(seed), []
    first = [0]                                   # zigzag 0, 1, n-1, 2, n-2, ...
    for i in range(1, n):
        first.append((i + 1) // 2 if i % 2 else n - i // 2)
    while len(orders) < rounds:
        label = rng.sample(names, n)
        square = [[(x + k) % n for x in first] for k in range(n)]
        for sq in [square] if n % 2 == 0 else [square, [row[::-1] for row in square]]:
            orders += [[label[x] for x in row] for row in rng.sample(sq, n)]
    return orders[:rounds]


def engines(a):
    e = {
        "runtime-fast": ([a.ours, "--model", a.model, "--threads", "4", "--warmup", "1", "--reps", "5"], {}),
        "llama.cpp kv=f32 fa=off": ([a.llama, a.gguf, "--kv", "f32", "--fa", "off"], {}),
        "llama.cpp kv=f16 fa=off": ([a.llama, a.gguf, "--kv", "f16", "--fa", "off"], {}),
        "llama.cpp kv=f16 fa=on": ([a.llama, a.gguf, "--kv", "f16", "--fa", "on"], {}),
        "llama.cpp kv=f32 fa=off bind": ([a.llama, a.gguf, "--kv", "f32", "--fa", "off"], BIND),
        "llama.cpp kv=f16 fa=on bind": ([a.llama, a.gguf, "--kv", "f16", "--fa", "on"], BIND),
        "llama.cpp-mkl kv=f32 fa=off": ([a.llama_mkl, a.gguf, "--kv", "f32", "--fa", "off"], {}),
        "llama.cpp-mkl kv=f32 fa=off nommap": ([a.llama_mkl, a.gguf, "--kv", "f32", "--fa", "off",
                                                "--load-mode", "none"], {}),
        "llama.cpp-mkl kv=f32 fa=off bind": ([a.llama_mkl, a.gguf, "--kv", "f32", "--fa", "off"], BIND),
        "llama.cpp-mkl kv=f16 fa=on": ([a.llama_mkl, a.gguf, "--kv", "f16", "--fa", "on"], {}),
        "llama.cpp-mkl kv=f16 fa=on bind": ([a.llama_mkl, a.gguf, "--kv", "f16", "--fa", "on"], BIND),
        # Round-2 additions (screening / fairness A/B).
        "runtime-fast prune=0": ([a.ours, "--model", a.model, "--threads", "4", "--warmup", "1", "--reps", "5"],
                                 {"RGR_FAST_PRUNE": "0"}),
        # Fresh, never-used KV cache for the single timed rep (no reuse across reps): fairness A/B.
        "runtime-fast fresh-cache reps=1": ([a.ours, "--model", a.model, "--threads", "4", "--warmup", "1",
                                             "--reps", "1"], {}),
        "llama.cpp kv=f16 fa=on active bind": ([a.llama, a.gguf, "--kv", "f16", "--fa", "on"], {**ACTIVE, **BIND}),
        "llama.cpp-mkl kv=f16 fa=on active": ([a.llama_mkl, a.gguf, "--kv", "f16", "--fa", "on"], ACTIVE),
        "llama.cpp-mkl kv=f16 fa=on active bind": ([a.llama_mkl, a.gguf, "--kv", "f16", "--fa", "on"],
                                                   {**ACTIVE, **BIND}),
        "llama.cpp-mkl kv=f16 fa=on nommap": ([a.llama_mkl, a.gguf, "--kv", "f16", "--fa", "on",
                                               "--load-mode", "none"], {}),
        "llama.cpp-mkl kv=f16 fa=on mkl-nodynamic": ([a.llama_mkl, a.gguf, "--kv", "f16", "--fa", "on"],
                                                     {"MKL_DYNAMIC": "FALSE", "MKL_NUM_THREADS": "4"}),
        "llama.cpp-mkl kv=f16 fa=on iomp": ([a.llama_mkl, a.gguf, "--kv", "f16", "--fa", "on"], IOMP),
        "llama.cpp-mkl kv=f32 fa=off active": ([a.llama_mkl, a.gguf, "--kv", "f32", "--fa", "off"], ACTIVE),
        "candle mkl": ([a.candle_mkl, a.model], {}),
        "candle mkl KMP_BLOCKTIME=0": ([a.candle_mkl, a.model], {"KMP_BLOCKTIME": "0"}),
        "candle mkl no-pretranspose": ([a.candle_mkl, a.model, "--no-pretranspose"], {}),
        "candle default": ([a.candle_default, a.model], {}),
        # Round-4 additions (screening: PROTOCOL.md and llamacpp/README.md, "Round-4 knobs").
        "llama.cpp-mkl kv=f16 fa=on nommap thp": ([a.llama_mkl, a.gguf, "--kv", "f16", "--fa", "on",
                                                   "--load-mode", "none"], THP),
        "llama.cpp-mkl kv=f16 fa=on nommap thp bind": ([a.llama_mkl, a.gguf, "--kv", "f16", "--fa", "on",
                                                        "--load-mode", "none"], {**THP, **BIND}),
        "candle mkl pool1": ([a.candle_mkl, a.model], POOL1),
        "candle mkl pool1 thp": ([a.candle_mkl, a.model], {**POOL1, **THP}),
        # Round-4 variant of ours: AMX-BF16 split-precision prefill (docs/fast-cpu-split-precision.md).
        "runtime-fast amx": ([a.ours, "--model", a.model, "--threads", "4", "--warmup", "1", "--reps", "5"],
                             {"RGR_FAST_AMX": "1"}),
        "runtime-fast amx3": ([a.ours, "--model", a.model, "--threads", "4", "--warmup", "1", "--reps", "5"],
                             {"RGR_FAST_AMX": "1", "RGR_FAST_AMX_PRODUCTS": "3"}),
    }
    if a.ours_old:
        e["runtime-fast r3"] = ([a.ours_old, "--model", a.model, "--threads", "4", "--warmup", "1", "--reps", "5"], {})
    if a.exact:
        missing = [k for k in a.exact if k not in e]
        if missing:
            raise SystemExit(f"unknown configurations: {missing}")
        e = {k: e[k] for k in a.exact}
    elif a.only:
        e = {k: v for k, v in e.items() if any(s in k for s in a.only)}
    return e


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/home/claude/bench-models/m")
    p.add_argument("--gguf", default="/home/claude/competitors/gguf/m-f32.gguf")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--out", default="/home/claude/competitors/results/run_all.json")
    p.add_argument("--ours", default=str(ROOT / "target/release/examples/bench"))
    p.add_argument("--ours-old", help='older binary of ours, run as "runtime-fast r3" (default: not run)')
    p.add_argument("--seed", type=int, default=1, help="seed of the round orders (recorded in the JSON)")
    p.add_argument("--llama", default="/home/claude/competitors/llama.cpp/build/bin/rgr-bench")
    p.add_argument("--llama-mkl", default="/home/claude/competitors/llama.cpp/build-mkl/bin/rgr-bench")
    p.add_argument("--candle-default", default="/home/claude/competitors/candle-bench-default")
    p.add_argument("--candle-mkl", default="/home/claude/competitors/candle-bench-mkl")
    p.add_argument("--only", nargs="*", help="keep configurations whose name contains any of these")
    p.add_argument("--exact", nargs="*", help="exactly these configurations")
    a = p.parse_args()
    configs = engines(a)
    runs = {name: [] for name in configs}
    orders = round_orders(list(configs), a.rounds, a.seed)
    # Knobs of ours must come from the configuration, never from the caller's shell.
    base_env = {k: v for k, v in os.environ.items() if not k.startswith("RGR_FAST_")}
    for r, order in enumerate(orders):
        for slot, name in enumerate(order):
            cmd, extra_env = configs[name]
            env = dict(base_env, **extra_env)
            load = os.getloadavg()[0]
            t = time.time()
            out = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=1800)
            if out.returncode != 0:
                print(f"{name}: FAILED\n{out.stderr[-2000:]}")
                continue
            j = json.loads(out.stdout[out.stdout.index("{"):])
            j["_load_before"] = load
            j["_load_after"] = os.getloadavg()[0]
            j["_round"] = r
            j["_slot"] = slot
            j["_env"] = extra_env
            j["_wall_start"] = t
            runs[name].append(j)
            print(f"round {r} {name:36s} prefill {j['median_prefill_tok_s']:8.1f}  decode {j['median_decode_tok_s']:6.1f}  "
                  f"load {load:4.1f}  {time.time() - t:5.1f}s  gen[:4]={j['generated'][:4]}", flush=True)
    summary = {}
    for name, js in runs.items():
        if js:
            summary[name] = {
                "prefill_tok_s": statistics.median(j["median_prefill_tok_s"] for j in js),
                "decode_tok_s": statistics.median(j["median_decode_tok_s"] for j in js),
                "runs": len(js),
                "tier": tier(name),
                "prefill_run_medians": [j["median_prefill_tok_s"] for j in js],
                "decode_run_medians": [j["median_decode_tok_s"] for j in js],
                "generated_consistent": len({tuple(j["generated"]) for j in js}) == 1,
            }
    print(json.dumps(summary, indent=2))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({
        "summary": summary, "runs": runs,
        "order": {"design": "williams", "seed": a.seed, "rounds": orders},
    }, indent=1))


if __name__ == "__main__":
    main()
