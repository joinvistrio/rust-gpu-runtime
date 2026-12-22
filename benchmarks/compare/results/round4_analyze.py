#!/usr/bin/env python3
"""Round-4 informational tables: per-configuration medians, CV, and the stage-1 test
(stats.test_config at alpha_stage1) of ours against every configuration.
Usage: python3 -I results/round4_analyze.py results/round4_screen.json  (from benchmarks/compare)"""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stats  # noqa: E402

path = sys.argv[1]
data, rounds = stats.load([path])
ours = "runtime-fast"
out = {"configs": {}, "tests": {}}
print(f"{len(rounds)} rounds")
print(f"{'configuration':44s} {'tier':5s} {'prefill med':>11s} {'min-max':>13s} {'CV%':>5s} "
      f"{'decode med':>10s} {'min-max':>11s} {'CV%':>5s}")
rows = []
for n, rr in data.items():
    p = [v["prefill"] for v in rr.values()]
    d = [v["decode"] for v in rr.values()]
    cv = lambda x: 100 * statistics.stdev(x) / statistics.mean(x)
    rows.append((statistics.median(d), n, p, d))
    out["configs"][n] = {"prefill_median": statistics.median(p), "decode_median": statistics.median(d),
                         "prefill_cv": cv(p), "decode_cv": cv(d), "runs": len(p),
                         "prefill_min": min(p), "prefill_max": max(p), "decode_min": min(d), "decode_max": max(d)}
for _, n, p, d in sorted(rows, key=lambda r: -statistics.median(r[2])):
    c = out["configs"][n]
    tier = "f16kv" if ("kv=f16" in n or "fa=on" in n) else "f32"
    print(f"{n:44s} {tier:5s} {c['prefill_median']:11.1f} {min(p):6.0f}-{max(p):6.0f} {c['prefill_cv']:5.1f} "
          f"{c['decode_median']:10.1f} {min(d):5.1f}-{max(d):5.1f} {c['decode_cv']:5.1f}")
gens = {v["gen"] for n in data for v in data[n].values()}
print(f"distinct generated sequences over all runs: {len(gens)}")
for metric in stats.METRICS:
    print(f"\n{metric}: ours vs every competitor configuration (alpha_stage1 = {stats.ALPHA_STAGE1}, floor {stats.FLOOR})")
    for comp in stats.COMPETITORS:
        names = [n for n in stats.competitor_configs(data, ours) if stats.competitor_of(n) == comp]
        tests = [stats.test_config(data, ours, n, metric, stats.ALPHA_STAGE1) for n in names]
        tests.sort(key=lambda t: t["hl_ratio"])
        for t in tests:
            print(f"  {t['config']:44s} HL {t['hl_ratio']:.3f} lower{100 * (1 - stats.ALPHA_STAGE1):.2f}% "
                  f"{t['hl_lower']:.3f} (t {t['t_lower']:.3f}) p {t['p']:.3g} win {t['win_frac']:.2f} "
                  f"min ratio {min(t['ratios']):.3f} trend z {t['trend_z']:+.2f}")
            out["tests"][f"{metric} | {t['config']}"] = t
json.dump(out, open(Path(path).with_name("round4_analysis.json"), "w"), indent=1, default=float)
