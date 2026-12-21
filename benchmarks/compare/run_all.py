#!/usr/bin/env python3
"""Run every engine configuration interleaved and summarize (see PROTOCOL.md).

Engines run one at a time, in rounds, so that slow drift in machine load hits
all of them alike. Each run is a full protocol invocation (1 warmup + 5 reps);
the score per configuration is the median of its per-run medians.

Usage: run_all.py --model DIR --gguf FILE --rounds 3 --out results.json
Binary locations default to the paths used by the harness READMEs and can be
overridden with --ours / --llama / --candle-default / --candle-mkl.
"""

import argparse
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def engines(a):
    e = {
        "runtime-fast": ([a.ours, "--model", a.model, "--threads", "4", "--warmup", "1", "--reps", "5"], {}),
        "llama.cpp kv=f32 fa=off": ([a.llama, a.gguf, "--kv", "f32", "--fa", "off"], {}),
        "llama.cpp kv=f16 fa=off": ([a.llama, a.gguf, "--kv", "f16", "--fa", "off"], {}),
        "llama.cpp kv=f16 fa=on": ([a.llama, a.gguf, "--kv", "f16", "--fa", "on"], {}),
        "candle mkl": ([a.candle_mkl, a.model], {}),
        "candle mkl KMP_BLOCKTIME=0": ([a.candle_mkl, a.model], {"KMP_BLOCKTIME": "0"}),
        "candle default": ([a.candle_default, a.model], {}),
    }
    if a.only:
        e = {k: v for k, v in e.items() if any(s in k for s in a.only)}
    return e


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/home/claude/bench-models/m")
    p.add_argument("--gguf", default="/home/claude/competitors/gguf/m-f32.gguf")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--out", default="/home/claude/competitors/results/run_all.json")
    p.add_argument("--ours", default=str(ROOT / "target/release/examples/bench"))
    p.add_argument("--llama", default="/home/claude/competitors/llama.cpp/build/bin/rgr-bench")
    p.add_argument("--candle-default", default="/home/claude/competitors/candle-bench-default")
    p.add_argument("--candle-mkl", default="/home/claude/competitors/candle-bench-mkl")
    p.add_argument("--only", nargs="*")
    a = p.parse_args()
    runs = {name: [] for name in engines(a)}
    for r in range(a.rounds):
        for name, (cmd, extra_env) in engines(a).items():
            env = dict(os.environ, **extra_env)
            load = os.getloadavg()[0]
            t = time.time()
            out = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=1800)
            if out.returncode != 0:
                print(f"{name}: FAILED\n{out.stderr[-2000:]}")
                continue
            j = json.loads(out.stdout[out.stdout.index("{"):])
            j["_load_before"] = load
            runs[name].append(j)
            print(f"round {r} {name:26s} prefill {j['median_prefill_tok_s']:8.1f}  decode {j['median_decode_tok_s']:6.1f}  "
                  f"load {load:4.1f}  {time.time() - t:5.1f}s  gen[:4]={j['generated'][:4]}", flush=True)
    summary = {}
    for name, js in runs.items():
        if js:
            summary[name] = {
                "prefill_tok_s": statistics.median(j["median_prefill_tok_s"] for j in js),
                "decode_tok_s": statistics.median(j["median_decode_tok_s"] for j in js),
                "runs": len(js),
                "generated_consistent": len({tuple(j["generated"]) for j in js}) == 1,
            }
    print(json.dumps(summary, indent=2))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"summary": summary, "runs": runs}, indent=1))


if __name__ == "__main__":
    main()
