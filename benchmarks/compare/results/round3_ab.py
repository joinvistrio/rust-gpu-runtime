#!/usr/bin/env python3
"""Round-3 informational A/B (not part of the decision rule): ours (gang decode, as shipped)
vs ours with RGR_FAST_DECODE=0 (per-op decode path, round-2 style) vs llama.cpp's best decode
configurations, interleaved with rotation, same protocol invocation as run_all.py.
Usage (from benchmarks/compare): python3 -I results/round3_ab.py ROUNDS OUT.json"""
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OURS = [str(ROOT / "target/release/examples/bench"), "--model", "/home/claude/bench-models/m",
        "--threads", "4", "--warmup", "1", "--reps", "5"]
LLAMA = "/home/claude/competitors/llama.cpp/build/bin/rgr-bench"
LLAMA_MKL = "/home/claude/competitors/llama.cpp/build-mkl/bin/rgr-bench"
GGUF = "/home/claude/competitors/gguf/m-f32.gguf"
CFG = {
    "runtime-fast": (OURS, {}),
    "runtime-fast decode=per-op": (OURS, {"RGR_FAST_DECODE": "0"}),
    "llama.cpp kv=f16 fa=off": ([LLAMA, GGUF, "--kv", "f16", "--fa", "off"], {}),
    "llama.cpp kv=f32 fa=off": ([LLAMA, GGUF, "--kv", "f32", "--fa", "off"], {}),
    "llama.cpp-mkl kv=f32 fa=off active": ([LLAMA_MKL, GGUF, "--kv", "f32", "--fa", "off"],
                                           {"OMP_WAIT_POLICY": "ACTIVE"}),
}
rounds, out = int(sys.argv[1]), sys.argv[2]
runs = {k: [] for k in CFG}
items = list(CFG.items())
for r in range(rounds):
    order = items[r % len(items):] + items[:r % len(items)]
    for name, (cmd, env) in order:
        t = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, **env), timeout=1800)
        if p.returncode != 0:
            print(f"{name}: FAILED {p.stderr[-500:]}")
            continue
        j = json.loads(p.stdout[p.stdout.index("{"):])
        j["_round"], j["_wall_start"] = r, t
        runs[name].append(j)
        print(f"round {r} {name:36s} prefill {j['median_prefill_tok_s']:8.1f} decode {j['median_decode_tok_s']:6.1f} "
              f"gen[:4]={j['generated'][:4]}", flush=True)
summary = {k: {"prefill": statistics.median(j["median_prefill_tok_s"] for j in v),
               "decode": statistics.median(j["median_decode_tok_s"] for j in v),
               "generated_all_equal": len({tuple(j["generated"]) for j in v}) == 1} for k, v in runs.items() if v}
print(json.dumps(summary, indent=1))
Path(out).write_text(json.dumps({"summary": summary, "runs": runs}, indent=1))
