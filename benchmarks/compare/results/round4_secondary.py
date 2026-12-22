#!/usr/bin/env python3
"""Round-4 secondary comparison, written and committed to before any round-4 data. NOT part of the
pass rule. Paired per-round ratios between variants of ours in the screening file: median,
Hodges-Lehmann, exact one-sided signed-rank p against ratio 1.00 (p_down: the opposite side),
one-sided 95 % exact lower and upper bounds, wins. Uncorrected p plus Holm over the 6 tests.
Usage: python3 -I results/round4_secondary.py results/round4_screen.json  (from benchmarks/compare)"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stats  # noqa: E402

PAIRS = [("runtime-fast", "runtime-fast r3"), ("runtime-fast amx", "runtime-fast"), ("runtime-fast amx3", "runtime-fast")]
data, rounds = stats.load([sys.argv[1]])
out, ps = {}, {}
for num, den in PAIRS:
    for metric in stats.METRICS:
        d, _, _ = stats.paired(data, num, den, metric)
        key = f"{metric}: {num} / {den}"
        p = stats.signed_rank_p(d, 0.0)
        ps[key] = p
        out[key] = {"n": len(d), "median": math.exp(np.median(d)), "hl": math.exp(stats.hl_estimate(d)),
                    "p": p, "p_down": stats.signed_rank_p(-d, 0.0), "lower95": math.exp(stats.hl_lower(d, 0.05)),
                    "upper95": math.exp(-stats.hl_lower(-d, 0.05)), "wins": int((d > 0).sum()),
                    "sd_log": float(d.std(ddof=1)), "trend_z": stats.kendall_trend(d)[1],
                    "ratios": [round(math.exp(x), 4) for x in d]}
h = stats.holm(ps, 0.05)
for k, r in out.items():
    r["holm_p"] = h[k][1]
    print(f"{k:50s} n={r['n']} median {r['median']:.3f} HL {r['hl']:.3f} [95% lower {r['lower95']:.3f}, upper {r['upper95']:.3f}] "
          f"p(>1) {r['p']:.4g} (Holm {r['holm_p']:.4g}) p(<1) {r['p_down']:.4g} wins {r['wins']}/{r['n']} "
          f"-> {'significant gain' if r['p'] <= 0.05 else 'significant loss' if r['p_down'] <= 0.05 else 'NOT significant'}")
json.dump(out, open(Path(sys.argv[1]).with_name("round4_secondary.json"), "w"), indent=1, default=float)
