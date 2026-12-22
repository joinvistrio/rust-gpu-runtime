#!/usr/bin/env python3
"""Round-2 scoring of a run_all.py JSON: per-configuration scores (median of per-run
medians), run-to-run spread (CV and min..max of the per-run medians) and same-round
paired ratios ours / best competitor run in that round (all tiers, and f32 tier only).

Usage: python3 -I round2_analyze.py round2.json [OURS_NAME ...]
"""

import json
import statistics
import sys


def tier(name):
    return "f16kv" if ("kv=f16" in name or "fa=on" in name) else "f32"


def cv(xs):
    return statistics.pstdev(xs) / statistics.mean(xs) if len(xs) > 1 else 0.0


def main():
    d = json.load(open(sys.argv[1]))
    ours_names = sys.argv[2:] or ["runtime-fast"]
    runs = d["runs"]
    ours_set = {n for n in runs if n.startswith("runtime-fast")}
    comps = [n for n in runs if n not in ours_set and runs[n]]
    out = {"configs": {}, "paired": {}}
    print(f"{'configuration':44s} tier  prefill  (min..max, cv)            decode (min..max, cv)")
    rows = []
    for n, js in runs.items():
        if not js:
            continue
        p = [j["median_prefill_tok_s"] for j in js]
        dd = [j["median_decode_tok_s"] for j in js]
        rows.append((statistics.median(p), n, p, dd))
        out["configs"][n] = {
            "tier": "f32" if n in ours_set else tier(n),
            "prefill": statistics.median(p), "prefill_min": min(p), "prefill_max": max(p), "prefill_cv": cv(p),
            "decode": statistics.median(dd), "decode_min": min(dd), "decode_max": max(dd), "decode_cv": cv(dd),
            "runs": len(js), "generated_consistent": len({tuple(j["generated"]) for j in js}) == 1,
            "load_before": [j.get("_load_before") for j in js],
        }
    for _, n, p, dd in sorted(rows, reverse=True):
        c = out["configs"][n]
        print(f"{n:44s} {c['tier']:5s} {c['prefill']:7.1f} ({min(p):6.0f}..{max(p):6.0f}, {100*c['prefill_cv']:4.1f}%)  "
              f"{c['decode']:6.1f} ({min(dd):5.1f}..{max(dd):5.1f}, {100*c['decode_cv']:4.1f}%)")

    def by_round(n):
        return {j["_round"]: j for j in runs.get(n, [])}

    for ours in ours_names:
        o = by_round(ours)
        for scope in ("all", "f32"):
            cs = [n for n in comps if scope == "all" or tier(n) == "f32"]
            res = {}
            for metric in ("prefill", "decode"):
                key = f"median_{metric}_tok_s"
                ratios, best_names = [], []
                for r in sorted(o):
                    cands = [(j[key], n) for n in cs for rr, j in by_round(n).items() if rr == r]
                    if not cands:
                        continue
                    best, bn = max(cands)
                    ratios.append(o[r][key] / best)
                    best_names.append(bn)
                # Also: ratio against one fixed configuration (the best-scoring competitor), per round.
                res[metric] = {
                    "ratios": ratios, "best_in_round": best_names,
                    "median": statistics.median(ratios), "min": min(ratios), "max": max(ratios),
                    "rounds_ahead": sum(x > 1 for x in ratios), "rounds": len(ratios),
                }
            out["paired"][f"{ours} vs best {scope}"] = res
            print(f"\npaired {ours} / best competitor run in the same round ({scope} tiers)")
            for metric, v in res.items():
                rs = ", ".join(f"{x:.3f}" for x in v["ratios"])
                print(f"  {metric:7s} [{rs}] median {v['median']:.3f} min {v['min']:.3f} max {v['max']:.3f} "
                      f"ahead {v['rounds_ahead']}/{v['rounds']}")
        # Same-round ratio against one fixed configuration: the best-scoring competitor per metric.
        for scope in ("all", "f32"):
            for metric in ("prefill", "decode"):
                cs = [n for n in comps if scope == "all" or tier(n) == "f32"]
                fixed = max(cs, key=lambda n: out["configs"][n][metric])
                f = by_round(fixed)
                key = f"median_{metric}_tok_s"
                ratios = [o[r][key] / f[r][key] for r in sorted(o) if r in f]
                out["paired"][f"{ours} vs fixed {scope} {metric}"] = {"config": fixed, "ratios": ratios}
                rs = ", ".join(f"{x:.3f}" for x in ratios)
                print(f"fixed {scope:3s} {metric:7s} vs {fixed}: [{rs}] median {statistics.median(ratios):.3f} "
                      f"min {min(ratios):.3f}")
    json.dump(out, open(sys.argv[1].replace(".json", "_analysis.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
