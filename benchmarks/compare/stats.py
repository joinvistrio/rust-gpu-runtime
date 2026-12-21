#!/usr/bin/env python3
"""Pre-registered decision rule for the competitive CPU benchmark (see STATS.md).

Depends only on the Python standard library and numpy. Reads run_all.py output JSON
({"summary": ..., "runs": {config: [run JSON, ...]}}, each run carrying "_round").

Sample unit: one run_all.py run of one configuration = 1 warmup + 5 timed reps; its
sample value is the run's median over the 5 reps (median_prefill_tok_s /
median_decode_tok_s). A round is one pass over all configurations (order rotated).
Paired statistic per round r: d_r = ln(ours_r / competitor_config_r).

Subcommands
  screen  SCREEN.json [--out plan.json]     candidate configurations per competitor and
                                            metric, early (stage-1) decisions, R from a
                                            power analysis, and the run_all.py command.
  confirm CONFIRM.json [...] [--plan plan.json]
                                            stage-2 test, Holm, overall verdict.
  legacy  RUN.json [...]                    the round-1/2 evaluator rule (max over configs
                                            in each round; margin > spread), for comparison.
  bias    [RUN.json]                        extreme-value (max-of-k) inflation, iid and
                                            parametric from a run's configurations.
  power                                     power of the rule (and of the legacy rule).
  selftest                                  exact-distribution checks + synthetic leads
                                            of 0 %, 3 % (= floor), 5 %, 15 %.

Run with: python3 -I benchmarks/compare/stats.py <subcommand> ...
"""

import argparse
import json
import math
import statistics
import sys

import numpy as np

# ---------------------------------------------------------------- pre-registered constants
ALPHA_TOTAL = 0.05          # family-wise one-sided error for "ours beats competitor" claims
ALPHA_STAGE1 = 0.0025       # per hypothesis, early decision from the screening (4 x 0.0025 = 0.01)
ALPHA_STAGE2 = 0.04         # Holm over the hypotheses left for the confirmation run
FLOOR = 1.03                # practical-significance floor on the ratio ours / competitor
MIN_WIN = 2.0 / 3.0         # ours ahead in at least this fraction of paired rounds, per config
WINDOW = 0.10               # screening: candidate configs within 10 % of the best median ...
TOP_K = 3                   # ... at most the top 3 per competitor and metric
DOMINATED = 0.75            # a competitor whose best screening median is < 0.75 x ours: top 1 only
MIN_SCREEN_ROUNDS = 12      # early decision possible from 10; 12 bound the selection error (STATS.md)
MIN_SCREEN_ROUNDS_LONG = 14 # required when R > 52 (end-to-end error verified per STATS.md)
MIN_R = 20                  # confirmation never shorter than this
DESIGN_LEAD = 1.10          # power target: 90 % power for a true 10 % lead ...
DESIGN_POWER = 0.90
DESIGN_SD = 0.13            # ... with paired log-ratio SD 0.13 (75th pct. of round-2 decode pairs)
DESIGN_GAPS = (0.0, 0.01, 0.02)  # the top-3 candidates' true gaps below the best, for power
METRICS = ("prefill", "decode")
COMPETITORS = ("llama.cpp", "candle")
OURS_FAMILY = "runtime-fast"     # other variants of ours (A/B configs) are never competitors


def competitor_of(name):
    if name.startswith("llama.cpp"):
        return "llama.cpp"      # default and MKL builds are one engine
    if name.startswith("candle"):
        return "candle"
    return name.split()[0]


# ---------------------------------------------------------------- loading
def load(paths_or_dicts):
    """-> {config: {round_key: {"prefill": v, "decode": v, "gen": tuple, "t": wall_start}}},
    plus the set of round keys. round_key = (file index, _round)."""
    data, rounds = {}, set()
    for fi, src in enumerate(paths_or_dicts):
        d = json.load(open(src)) if isinstance(src, str) else src
        for name, js in d["runs"].items():
            for idx, j in enumerate(js):
                key = (fi, j.get("_round", idx))   # older files: list order = round order
                rounds.add(key)
                data.setdefault(name, {})[key] = {
                    "prefill": j["median_prefill_tok_s"], "decode": j["median_decode_tok_s"],
                    "gen": tuple(j.get("generated", ())), "t": j.get("_wall_start"),
                }
    return data, sorted(rounds)


def competitor_configs(data, ours):
    return [n for n in data if n != ours and not n.startswith(OURS_FAMILY)]


def paired(data, ours, comp, metric):
    """Paired log ratios over rounds in which the competitor config ran. A round where the
    competitor ran but ours did not (ours failed) counts as d = -inf: a loss, never dropped.
    A failed competitor run drops that pair (neutral)."""
    o, c = data.get(ours, {}), data[comp]
    keys = sorted(c)
    d, pos = [], []
    for k in keys:
        if k in o:
            d.append(math.log(o[k][metric] / c[k][metric]))
            to, tc = o[k]["t"], c[k]["t"]
            pos.append(None if to is None or tc is None else (to < tc))
        else:
            d.append(-math.inf)
            pos.append(None)
    return np.array(d), keys, pos


# ---------------------------------------------------------------- exact signed-rank machinery
def _null_dist(weights):
    """Exact null distribution of sum of weights over a random sign subset (each w.p. 1/2)."""
    weights = [int(w) for w in weights]
    dist = np.zeros(sum(weights) + 1)
    dist[0] = 1.0
    top = 0
    for w in weights:
        new = dist * 0.5
        new[w:top + w + 1] += 0.5 * dist[:top + 1]
        dist = new
        top += w
    return dist


_UNTIED = {}


def untied_cdf(n):
    if n not in _UNTIED:
        _UNTIED[n] = np.cumsum(_null_dist(range(1, n + 1)))
    return _UNTIED[n]


def _midranks(a):
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a))
    sa = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def signed_rank_p(d, theta0):
    """One-sided exact p-value for H0: location of d <= theta0 vs > theta0 (Wilcoxon
    signed-rank, zeros dropped, exact with ties via doubled mid-ranks)."""
    x = np.asarray(d, float) - theta0
    x = x[x != 0]
    n = len(x)
    if n == 0:
        return 1.0
    r2 = np.rint(2 * _midranks(np.abs(x))).astype(int)
    t2 = int(r2[x > 0].sum())
    dist = _null_dist(r2)
    return float(dist[t2:].sum())


def walsh(d):
    d = np.asarray(d, float)
    i, j = np.triu_indices(len(d))
    return np.sort((d[i] + d[j]) / 2)


def hl_estimate(d):
    return float(np.median(walsh(d))) if len(d) else float("nan")


def hl_lower(d, alpha):
    """Exact one-sided (1 - alpha) lower confidence bound for the Hodges-Lehmann location:
    the k-th smallest Walsh average, k = largest with P(T+ <= k-1) <= alpha."""
    n = len(d)
    if n == 0:
        return -math.inf
    cdf = untied_cdf(n)
    ks = np.nonzero(cdf <= alpha)[0]      # values c = k-1 with P(T+ <= c) <= alpha
    if len(ks) == 0:
        return -math.inf
    k = int(ks[-1]) + 1
    return float(walsh(d)[k - 1])


def t_lower(d, alpha):
    d = np.asarray(d, float)
    if len(d) < 2 or not np.all(np.isfinite(d)):
        return float("nan")
    return float(d.mean() - _t_quantile(1 - alpha, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d)))


def _t_quantile(p, df):
    """Student t quantile (p > 0.5): bisection on the CDF, which is integrated numerically
    from the density with Simpson's rule (stdlib + numpy only)."""
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)

    def cdf(t):
        x = np.linspace(0.0, t, 2001)
        f = c * (1 + x * x / df) ** (-(df + 1) / 2)
        h = t / 2000
        return 0.5 + h / 3 * (f[0] + f[-1] + 4 * f[1:-1:2].sum() + 2 * f[2:-1:2].sum())
    lo, hi = 0.0, 100.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def boot_lower(d, alpha, n_boot=4000, seed=1):
    d = np.asarray(d, float)
    if len(d) < 2 or not np.all(np.isfinite(d)):
        return float("nan")
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    return float(np.quantile(means, alpha))


def kendall_trend(d):
    """Kendall tau of d against round order, normal-approximation z (diagnostic only)."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 4:
        return float("nan"), float("nan")
    s = sum(np.sign(d[j] - d[i]) for i in range(n) for j in range(i + 1, n))
    tau = s / (n * (n - 1) / 2)
    z = 3 * s / math.sqrt(n * (n - 1) * (2 * n + 5) / 2)
    return float(tau), float(z)


def holm(pvals, alpha):
    """Holm step-down. pvals: {name: p}. -> {name: (reject, adjusted p)}."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running, still = {}, 0.0, True
    for i, (name, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        still = still and p <= alpha / (m - i)
        out[name] = (still, adj)
    return out


# ---------------------------------------------------------------- per-config test
def test_config(data, ours, comp, metric, alpha, floor=FLOOR):
    d, keys, pos = paired(data, ours, comp, metric)
    th = math.log(floor)
    fin = d[np.isfinite(d)]
    before = [x for x, p in zip(d, pos) if p is True and np.isfinite(x)]
    after = [x for x, p in zip(d, pos) if p is False and np.isfinite(x)]
    tau, z = kendall_trend(d)
    return {
        "config": comp, "n": int(len(d)), "ours_failed": int(np.sum(~np.isfinite(d))),
        "ratios": [round(math.exp(x), 4) if np.isfinite(x) else 0.0 for x in d],
        "hl_ratio": math.exp(hl_estimate(d)),
        "gm_ratio": float(math.exp(fin.mean())) if len(fin) else float("nan"),
        "p": signed_rank_p(d, th),
        "hl_lower": math.exp(hl_lower(d, alpha)) if len(d) else 0.0,
        "t_lower": math.exp(t_lower(d, alpha)) if np.isfinite(t_lower(d, alpha)) else float("nan"),
        "boot_lower": math.exp(boot_lower(d, alpha)) if np.isfinite(boot_lower(d, alpha)) else float("nan"),
        "win_frac": float(np.mean(d > 0)) if len(d) else 0.0,
        "trend_tau": tau, "trend_z": z,
        "ours_first_gm": float(math.exp(np.mean(before))) if before else float("nan"),
        "ours_second_gm": float(math.exp(np.mean(after))) if after else float("nan"),
    }


def screen_medians(data, names, metric):
    rows = []
    for n in names:
        v = [r[metric] for r in data[n].values()]
        rows.append((statistics.median(v), statistics.mean(v), max(v), n))
    rows.sort(reverse=True)   # median, ties to the higher mean, then the higher max
    return rows


def candidates(data, ours, metric, comp_name):
    names = [n for n in competitor_configs(data, ours) if competitor_of(n) == comp_name]
    if not names:
        return [], []
    rows = screen_medians(data, names, metric)
    best = rows[0][0]
    ours_med = statistics.median(r[metric] for r in data[ours].values())
    k = 1 if best < DOMINATED * ours_med else TOP_K
    sel = [n for (m, _, _, n) in rows if m >= (1 - WINDOW) * best][:k]
    return sel, rows


# ---------------------------------------------------------------- power
def simulate_rule_power(R, lead, sd=DESIGN_SD, gaps=DESIGN_GAPS, alpha=ALPHA_STAGE2, floor=FLOOR,
                        min_win=MIN_WIN, sims=2000, seed=7, heavy=False):
    """P(stage-2 PASS for one competitor-metric) with len(gaps) candidate configs (IUT: all
    must pass). Ours' and each config's independent noise have SD sd/sqrt(2) on the log
    scale (a common per-round factor cancels in the ratio). heavy: t(4) noise, same SD."""
    rng = np.random.default_rng(seed)
    k = len(gaps)
    s = sd / math.sqrt(2)
    if heavy:
        e = rng.standard_t(4, (sims, R, k + 1)) / math.sqrt(2.0)
    else:
        e = rng.standard_normal((sims, R, k + 1))
    mu_c = -np.array(gaps)
    d = (math.log(lead) + s * e[:, :, :1]) - (mu_c + s * e[:, :, 1:])   # sims x R x k
    th = math.log(floor)
    # exact signed-rank critical value (untied, continuous data)
    dist = _null_dist(range(1, R + 1))
    tail = np.cumsum(dist[::-1])[::-1]            # tail[t] = P(T >= t)
    crit = int(np.nonzero(tail <= alpha)[0][0])   # reject iff T+ >= crit
    i, j = np.triu_indices(R)
    x = d - th
    walsh_pos = ((x[:, i, :] + x[:, j, :]) > 0).sum(axis=1)   # T+ = #positive Walsh averages
    ok = (walsh_pos >= crit) & ((d > 0).mean(axis=1) >= min_win - 1e-12)
    return float(ok.all(axis=1).mean())


def simulate_procedure(lead, bump, n_configs=14, n_screen=MIN_SCREEN_ROUNDS, R=52, sd_run=0.09,
                       sims=2000, seed=13, floor=FLOOR, min_win=MIN_WIN, alpha=ALPHA_STAGE2):
    """End-to-end (screening selection + stage-2 test) P(PASS) for one competitor-metric whose
    n_configs configurations are equal except one that is `bump` x faster. `lead` is ours'
    true ratio to that competitor's TRUE best configuration. Each run has log SD sd_run."""
    rng = np.random.default_rng(seed)
    mu = np.zeros(n_configs)
    mu[0] = math.log(bump)
    med = np.median(mu + sd_run * rng.standard_normal((sims, n_screen, n_configs)), axis=1)
    order = np.argsort(-med, axis=1)
    best = med[np.arange(sims), order[:, 0]]
    sel = order[:, :TOP_K]
    keep = np.take_along_axis(med, sel, axis=1) >= best[:, None] + math.log(1 - WINDOW)
    mu_sel = mu[sel]                                                   # sims x k
    e_o = rng.standard_normal((sims, R, 1))
    e_c = rng.standard_normal((sims, R, TOP_K))
    d = (math.log(lead) + mu.max() + sd_run * e_o) - (mu_sel[:, None, :] + sd_run * e_c)
    dist = _null_dist(range(1, R + 1))
    tail = np.cumsum(dist[::-1])[::-1]
    crit = int(np.nonzero(tail <= alpha)[0][0])
    i, j = np.triu_indices(R)
    x = d - math.log(floor)
    tpos = ((x[:, i, :] + x[:, j, :]) > 0).sum(axis=1)
    ok = (tpos >= crit) & ((d > 0).mean(axis=1) >= min_win - 1e-12)
    ok = ok | ~keep                                    # configs outside the window are not run
    return float(ok.all(axis=1).mean())


def choose_R(n_configs_in_run, sd=DESIGN_SD, lead=DESIGN_LEAD, gaps=DESIGN_GAPS):
    """Smallest R >= MIN_R, multiple of the run's configuration count (balanced rotation),
    with simulated power >= DESIGN_POWER."""
    step = max(1, n_configs_in_run)
    R = step * math.ceil(MIN_R / step)
    while R < 400:
        if simulate_rule_power(R, lead, sd=sd, gaps=gaps) >= DESIGN_POWER:
            return R
        R += step
    return R


# ---------------------------------------------------------------- subcommands
def cmd_screen(a):
    data, rounds = load(a.json)
    ours = a.ours
    if ours not in data:
        raise SystemExit(f"{ours} not in {a.json}")
    n_rounds = len({k for k in data[ours]})
    plan = {"ours": ours, "screen_files": a.json, "screen_rounds": n_rounds, "early": {},
            "candidates": {}, "constants": constants(), "complete": True}
    print(f"screening: {a.json}, ours = {ours}, {n_rounds} rounds")
    if n_rounds < MIN_SCREEN_ROUNDS:
        print(f"  (fewer than {MIN_SCREEN_ROUNDS} rounds: no early decision is possible)")
    run_cfgs = []
    sds = []
    for comp in COMPETITORS:
        for metric in METRICS:
            sel, rows = candidates(data, ours, metric, comp)
            hyp = f"{metric} vs {comp}"
            if not rows:
                print(f"\n{hyp}: no configuration of {comp} in the screening -> SCREENING INCOMPLETE: "
                      f"rerun the screening with {comp}'s configurations")
                plan["early"][hyp] = {"pass": False, "reason": "not screened"}
                plan["complete"] = False
                plan["candidates"][hyp] = []
                continue
            print(f"\n{hyp}: screening medians (best first)")
            for m, mean, mx, n in rows:
                print(f"  {'*' if n in sel else ' '} {n:44s} {m:9.1f}")
            # early decision: ours vs EVERY configuration of this competitor (IUT, no selection)
            tests = [test_config(data, ours, n, metric, ALPHA_STAGE1) for n in [r[3] for r in rows]]
            early = (n_rounds >= MIN_SCREEN_ROUNDS
                     and all(t["p"] <= ALPHA_STAGE1 and t["win_frac"] >= MIN_WIN - 1e-12 for t in tests))
            worst = max(tests, key=lambda t: t["p"])
            print(f"  early test vs all {len(tests)} configs: max p {worst['p']:.4g} ({worst['config']}), "
                  f"min win {min(t['win_frac'] for t in tests):.2f} -> {'EARLY PASS' if early else 'to confirmation'}")
            plan["early"][hyp] = {"pass": bool(early), "max_p": worst["p"], "configs": len(tests)}
            plan["candidates"][hyp] = sel
            if not early:
                run_cfgs += [n for n in sel if n not in run_cfgs]
                sds += [float(np.std(paired(data, ours, n, metric)[0], ddof=1)) for n in sel]
    sd = max(DESIGN_SD, float(np.quantile(sds, 0.75))) if sds else DESIGN_SD
    n_in_run = len(run_cfgs) + 1
    R = choose_R(n_in_run, sd=sd) if run_cfgs else 0
    plan.update({"confirm_configs": [ours] + run_cfgs, "R": R, "design_sd": sd})
    need = MIN_SCREEN_ROUNDS_LONG if R > 52 else MIN_SCREEN_ROUNDS
    if run_cfgs and n_rounds < need:
        plan["complete"] = False
        print(f"\nSCREENING TOO SHORT: {n_rounds} rounds < {need} required for R = {R} "
              f"(the selection error is bounded only with >= {need} screening rounds)")
    print(f"\ndesign SD of paired log ratios: {sd:.3f} (max of {DESIGN_SD} and the 75th percentile "
          f"over the candidates' screening pairs)")
    if run_cfgs:
        power = simulate_rule_power(R, DESIGN_LEAD, sd=sd)
        print(f"R = {R} rounds ({n_in_run} configurations per round, R a multiple of {n_in_run}); "
              f"simulated power {power:.2f} for a true {100 * (DESIGN_LEAD - 1):.0f} % lead")
        cfgs = " ".join(f'"{n}"' for n in [ours] + run_cfgs)
        if not plan["complete"]:
            print("\nSCREENING INCOMPLETE (too short, or a required competitor was not screened): rerun the "
                  "screening; a confirmation on this plan ends INCOMPLETE")
        print("\nconfirmation command (fresh run, nothing else changed):")
        print(f"  python3 benchmarks/compare/run_all.py --exact {cfgs} --rounds {R} "
              f"--out benchmarks/compare/results/<round>_confirm.json")
        print(f"then: python3 -I benchmarks/compare/stats.py confirm <round>_confirm.json --plan {a.out or 'plan.json'}")
    else:
        print("every hypothesis decided early; no confirmation run needed")
    if a.out:
        json.dump(plan, open(a.out, "w"), indent=1)
        print(f"plan written to {a.out}")


def constants():
    return {"alpha_total": ALPHA_TOTAL, "alpha_stage1": ALPHA_STAGE1, "alpha_stage2": ALPHA_STAGE2,
            "floor": FLOOR, "min_win": MIN_WIN, "window": WINDOW, "top_k": TOP_K,
            "min_screen_rounds": MIN_SCREEN_ROUNDS,
            "min_screen_rounds_long": MIN_SCREEN_ROUNDS_LONG, "min_R": MIN_R, "design_lead": DESIGN_LEAD,
            "design_power": DESIGN_POWER, "design_sd": DESIGN_SD}


def evaluate(paths_or_dicts, ours, plan=None, quiet=False):
    data, rounds = load(paths_or_dicts)
    out = {"hypotheses": {}, "verdict": None, "notes": []}
    say = (lambda *x: None) if quiet else print
    if ours not in data:
        raise SystemExit(f"{ours} not in confirmation data")
    comps = competitor_configs(data, ours)
    early = (plan or {}).get("early", {})
    pvals, results = {}, {}
    for comp in COMPETITORS:
        for metric in METRICS:
            hyp = f"{metric} vs {comp}"
            if early.get(hyp, {}).get("pass"):
                results[hyp] = {"status": "EARLY PASS", "stage": 1}
                continue
            cfgs = [n for n in comps if competitor_of(n) == comp]
            missing = [n for n in (plan or {}).get("candidates", {}).get(hyp, []) if n not in data]
            if not cfgs or missing:
                results[hyp] = {"status": "INCOMPLETE", "missing": missing or [f"no {comp} configuration"]}
                continue
            tests = [test_config(data, ours, n, metric, ALPHA_STAGE2) for n in cfgs]
            p = max(t["p"] for t in tests)                       # intersection-union
            results[hyp] = {"stage": 2, "tests": tests, "p": p,
                            "win_ok": all(t["win_frac"] >= MIN_WIN - 1e-12 for t in tests)}
            pvals[hyp] = p
    h = holm(pvals, ALPHA_STAGE2) if pvals else {}
    for hyp, r in results.items():
        if r.get("stage") == 2:
            rej, adj = h[hyp]
            r["holm_adj_p"] = adj
            r["status"] = "PASS" if (rej and r["win_ok"]) else "FAIL"
    statuses = [r["status"] for r in results.values()]
    if plan is not None and not plan.get("complete", True):
        statuses.append("INCOMPLETE")
        out["notes"].append("the plan's screening was incomplete (too short or a competitor missing)")
    verdict = ("PASS" if all(s in ("PASS", "EARLY PASS") for s in statuses)
               else "INCOMPLETE" if "INCOMPLETE" in statuses and "FAIL" not in statuses else "FAIL")
    out["hypotheses"], out["verdict"] = results, verdict
    gens = {v["gen"] for n in data for v in data[n].values() if v["gen"]}
    if len(gens) > 1:
        out["notes"].append("generated tokens differ between runs: check the accuracy gate")

    say(f"confirmation: ours = {ours}, {len(rounds)} rounds; alpha stage 2 = {ALPHA_STAGE2} (Holm), "
        f"floor {FLOOR}, min win fraction {MIN_WIN:.3f}")
    for hyp, r in results.items():
        say(f"\n{hyp}: {r['status']}" + (f"  (IUT p = {r['p']:.4g}, Holm-adjusted {r['holm_adj_p']:.4g})"
                                         if r.get("stage") == 2 else ""))
        if r.get("missing"):
            say(f"  missing: {r['missing']}")
        for t in r.get("tests", []):
            say(f"  {t['config']:40s} n={t['n']:2d} HL {t['hl_ratio']:.3f} lower{100 * (1 - ALPHA_STAGE2):.0f}% "
                f"{t['hl_lower']:.3f} (t {t['t_lower']:.3f}, boot {t['boot_lower']:.3f}) p {t['p']:.4g} "
                f"win {t['win_frac']:.2f}" + (f" ours-failed {t['ours_failed']}" if t["ours_failed"] else "")
                + (f"  [trend z {t['trend_z']:+.1f}]" if abs(t["trend_z"]) > 2.58 else ""))
    say(f"\nVERDICT: {verdict}")
    for n in out["notes"]:
        say(f"note: {n}")
    return out


def cmd_confirm(a):
    plan = json.load(open(a.plan)) if a.plan else None
    ours = a.ours or (plan or {}).get("ours", "runtime-fast")
    out = evaluate(a.json, ours, plan)
    if a.json_out:
        json.dump(out, open(a.json_out, "w"), indent=1, default=float)


def legacy(data, ours, metric, scope_f32=False):
    comps = competitor_configs(data, ours)
    o = data[ours]
    ratios = []
    for k in sorted(o):
        vals = [data[n][k][metric] for n in comps if k in data[n]]
        if vals:
            ratios.append(o[k][metric] / max(vals))
    med = statistics.median(ratios)
    sd = statistics.stdev(ratios) if len(ratios) > 1 else float("inf")
    return ratios, med, sd, (med - 1) > sd


def cmd_legacy(a):
    data, _ = load(a.json)
    for metric in METRICS:
        r, med, sd, ok = legacy(data, a.ours, metric)
        print(f"{metric:7s} ours / per-round max over {len(competitor_configs(data, a.ours))} configs: "
              f"median {med:.3f}, sd {sd:.3f}, ahead {sum(x > 1 for x in r)}/{len(r)} -> "
              f"{'PASS' if ok else 'FAIL'} (legacy: median margin > sd of ratios)")


def expected_max_iid(k, cv, sims=200000, seed=3):
    rng = np.random.default_rng(seed)
    s = math.sqrt(math.log(1 + cv * cv))
    x = np.exp(s * rng.standard_normal((sims, k)) - s * s / 2)   # lognormal, mean 1
    return float(x.max(axis=1).mean()), float(np.median(x.max(axis=1)))


def cmd_bias(a):
    print("E[max of k iid lognormal runs] / true mean (and median of the max):")
    print("   k " + "".join(f"   CV {int(100 * c):2d}%      " for c in (0.05, 0.08, 0.10, 0.12)))
    for k in (1, 2, 3, 6, 10, 14):
        row = [expected_max_iid(k, c, sims=40000) for c in (0.05, 0.08, 0.10, 0.12)]
        print(f"  {k:2d} " + "".join(f"  {m:.3f} ({md:.3f})" for m, md in row))
    for path in a.json or []:
        data, _ = load([path])
        comps = competitor_configs(data, a.ours)
        print(f"\n{path}: {len(comps)} competitor configurations")
        for metric in METRICS:
            meds = {n: statistics.median(v[metric] for v in data[n].values()) for n in comps}
            best = max(meds.values())
            keys = sorted(data[a.ours])
            per_round_max = [max(data[n][k][metric] for n in comps if k in data[n]) for k in keys]
            emp = statistics.median(per_round_max) / best
            # parametric: each config lognormal around its own median with its own CV
            rng = np.random.default_rng(5)
            sims = 20000
            mx = np.zeros(sims)
            for n in comps:
                v = np.log([x[metric] for x in data[n].values()])
                mx = np.maximum(mx, np.exp(np.log(meds[n]) + v.std(ddof=1) * rng.standard_normal(sims)))
            print(f"  {metric:7s} best config median {best:8.1f}; median per-round max {emp:.3f} x best "
                  f"(empirical); parametric E[max] {mx.mean() / best:.3f} x, median {np.median(mx) / best:.3f} x")
            for comp, (p_miss, q95, worst) in selection_regret(data, a.ours, metric, sims=2000).items():
                sweep = [(selection_regret(data, a.ours, metric, sims=1000, bump=1 + b / 100)[comp][1], b)
                         for b in range(1, 13)]
                q, b = max(sweep)
                print(f"    screening ({MIN_SCREEN_ROUNDS} rounds, top {TOP_K}) vs {comp}: observed medians as truth: "
                      f"best missed {100 * p_miss:.0f} %, regret 95th pct {100 * q95:.1f} % (max {100 * worst:.1f} %); "
                      f"one config b % faster than the rest, worst b = {b} %: regret 95th pct {100 * q:.1f} %")


def selection_regret(data, ours, metric, n_screen=MIN_SCREEN_ROUNDS, sims=4000, seed=9, bump=None):
    """Screening picks the top candidates (WINDOW, TOP_K) by median of n_screen noisy runs.
    Regret = true best config / best true config among those selected - 1. Truth = the
    observed config medians (or, with bump, all configs equal and one config bump x faster);
    noise = each config's observed log SD."""
    rng = np.random.default_rng(seed)
    out = {}
    for comp in COMPETITORS:
        names = [n for n in competitor_configs(data, ours) if competitor_of(n) == comp]
        if len(names) < 2:
            continue
        mu = np.log([statistics.median(v[metric] for v in data[n].values()) for n in names])
        if bump:
            mu = np.zeros(len(names))
            mu[0] = math.log(bump)
        sd = np.array([np.std(np.log([v[metric] for v in data[n].values()]), ddof=1) for n in names])
        x = mu + sd * rng.standard_normal((sims, n_screen, len(names)))
        med = np.median(x, axis=1)                                   # sims x configs
        order = np.argsort(-med, axis=1)
        best_obs = np.take_along_axis(med, order[:, :1], axis=1)
        regrets = []
        for s_ in range(sims):
            sel = [c for c in order[s_, :TOP_K] if med[s_, c] >= best_obs[s_, 0] + math.log(1 - WINDOW)]
            regrets.append(math.exp(mu.max() - mu[sel].max()) - 1)
        regrets = np.array(regrets)
        out[comp] = (float(np.mean(regrets > 0)), float(np.quantile(regrets, 0.95)), float(regrets.max()))
    return out


def simulate_legacy_power(R, lead, data, ours, metric, sims=2000, seed=11):
    """P(legacy PASS) when ours is `lead` x the best config's true median, configs as observed."""
    comps = competitor_configs(data, ours)
    meds = np.array([statistics.median(v[metric] for v in data[n].values()) for n in comps])
    sds = np.array([np.std(np.log([v[metric] for v in data[n].values()]), ddof=1) for n in comps])
    so = float(np.std(np.log([v[metric] for v in data[ours].values()]), ddof=1))
    rng = np.random.default_rng(seed)
    c = np.log(meds) + sds * rng.standard_normal((sims, R, len(comps)))
    o = math.log(lead * meds.max()) + so * rng.standard_normal((sims, R))
    r = np.exp(o - c.max(axis=2))
    med = np.median(r, axis=1)
    sd = r.std(axis=1, ddof=1)
    return float(((med - 1) > sd).mean())


def cmd_power(a):
    print(f"Rule (stage 2): alpha {ALPHA_STAGE2}, floor {FLOOR}, min win {MIN_WIN:.3f}, "
          f"IUT over {len(DESIGN_GAPS)} configs with true gaps {DESIGN_GAPS}")
    leads = (1.00, 1.03, 1.05, 1.08, 1.10, 1.12, 1.15, 1.20)
    for sd in (0.10, 0.13, 0.16):
        print(f"\n paired log-ratio SD {sd}:  lead " + " ".join(f"{100 * (l - 1):5.0f}%" for l in leads))
        for R in (10, 16, 20, 25, 30, 36, 40, 50):
            print(f"   R={R:3d}" + " " * 18 + " ".join(f"{simulate_rule_power(R, l, sd=sd, sims=a.sims):6.2f}"
                                                   for l in leads))
    bumps = (1.0, 1.03, 1.05, 1.07, 1.08, 1.10, 1.15)
    for ns, R in ((MIN_SCREEN_ROUNDS, 52), (MIN_SCREEN_ROUNDS_LONG, 60)):
        print(f"\nEnd-to-end P(PASS) incl. screening selection ({ns} screening rounds, top {TOP_K}, R = {R}), "
              f"competitor with 14 configs, 13 equal and one b % faster; run log SD 0.09; 4000 simulations:")
        print("   ours / true best   b = " + " ".join(f"{100 * (b - 1):5.0f}%" for b in bumps))
        for lead in (1.00, 1.03, 1.05, 1.10):
            print(f"   {lead:.2f}" + " " * 18 + " ".join(
                f"{simulate_procedure(lead, b, n_screen=ns, R=R, sims=4000, seed=21):6.3f}" for b in bumps))
    if a.json:
        data, _ = load([a.json])
        print(f"\nLegacy rule (ours / per-round max over all configs, PASS if median margin > sd),"
              f" configs as in {a.json}:")
        for metric in METRICS:
            print(f"  {metric}: lead " + " ".join(f"{100 * (l - 1):5.0f}%" for l in leads + (1.25, 1.30)))
            for R in (7, 17, 40):
                print(f"   R={R:3d}       " + " ".join(f"{simulate_legacy_power(R, l, data, a.ours, metric):6.2f}"
                                                   for l in leads + (1.25, 1.30)))


# ---------------------------------------------------------------- self-test
def synth(R, lead, seed, sd=DESIGN_SD, gaps=DESIGN_GAPS, heavy=False, outlier=False):
    """Synthetic run_all.py JSON: ours + len(gaps) llama.cpp configs + 1 candle config, for
    both metrics; a common per-round factor (VM drift) multiplies every engine in a round."""
    rng = np.random.default_rng(seed)
    s = sd / math.sqrt(2)
    names = ["runtime-fast"] + [f"llama.cpp synth{i}" for i in range(len(gaps))] + ["candle synth"]
    base = {"prefill": 2000.0, "decode": 85.0}
    runs = {n: [] for n in names}
    for r in range(R):
        drift = 0.15 * math.sin(r / 3) + 0.05 * rng.standard_normal()
        for idx, n in enumerate(names):
            j = {"_round": r, "_wall_start": r * 100 + ((idx + r) % len(names)), "generated": [1, 2, 3]}
            for m, b in base.items():
                e = rng.standard_t(4) / math.sqrt(2) if heavy else rng.standard_normal()
                if n == "runtime-fast":
                    mu = math.log(b * lead)
                elif n.startswith("candle"):
                    mu = math.log(b * 0.5)
                else:
                    mu = math.log(b) - gaps[idx - 1]
                v = math.exp(mu + drift + s * e)
                if outlier and n == "runtime-fast" and r == 0:
                    v *= 0.5          # one catastrophic run of ours: must not be discarded
                j[f"median_{m}_tok_s"] = v
            runs[n].append(j)
    return {"summary": {}, "runs": runs}


def cmd_selftest(a):
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("  ok   " if cond else "  FAIL ") + msg)
        ok = ok and cond

    print("exact signed-rank distribution")
    c10 = untied_cdf(10)
    check(abs(c10[10] - 43 / 1024) < 1e-12, f"n=10: P(T+ <= 10) = {c10[10]:.5f} (table 0.04199)")
    check(abs(c10[8] - 25 / 1024) < 1e-12, f"n=10: P(T+ <= 8) = {c10[8]:.5f} (table 0.02441)")
    check(abs(signed_rank_p(np.arange(1, 8), 0) - 1 / 128) < 1e-12, "n=7 all positive: p = 1/128")
    check(abs(signed_rank_p([1, 1, 1, -1], 0) - 5 / 16) < 1e-12, "ties: [1,1,1,-1] p = 5/16")
    d = np.array([0.3, -0.1, 0.2, 0.5, 0.05, 0.15, 0.25, -0.05, 0.4, 0.1])
    lb = hl_lower(d, 0.05)
    check(abs(lb - walsh(d)[10]) < 1e-12, "n=10, alpha 0.05: lower bound = 11th smallest Walsh average")
    check((signed_rank_p(d, lb - 1e-9) <= 0.05) and (signed_rank_p(d, lb + 1e-9) > 0.05),
          "CI and test agree at the bound")
    check(abs(holm({"a": 0.01, "b": 0.04, "c": 0.03}, 0.05)["b"][1] - 0.06) < 1e-12
          and not holm({"a": 0.01, "b": 0.04, "c": 0.03}, 0.05)["b"][0], "Holm step-down")
    check(abs(_t_quantile(0.95, 9) - 1.8331) < 1e-3, f"t quantile 0.95, df 9 = {_t_quantile(0.95, 9):.4f}")

    R = a.rounds
    print(f"\nsynthetic confirmation runs: R = {R}, 3 llama.cpp configs (gaps 0/1/2 %; or 1) + candle at 0.5x,"
          f" paired SD {DESIGN_SD}, common drift; {a.reps} datasets per lead")
    print("  lead   PASS rate (rule)   decode-vs-llama PASS   legacy PASS (decode)")
    rates = {}
    for lead, heavy, outl, gaps in ((1.00, False, False, DESIGN_GAPS), (1.03, False, False, DESIGN_GAPS),
                                    (1.03, False, False, (0.0,)), (1.03, True, False, (0.0,)),
                                    (1.05, False, False, DESIGN_GAPS), (1.10, False, False, DESIGN_GAPS),
                                    (1.15, False, False, DESIGN_GAPS), (1.15, True, True, DESIGN_GAPS)):
        passes = dec = leg = 0
        for s in range(a.reps):
            dset = synth(R, lead, seed=1000 * s + int(lead * 100) + heavy + 7 * len(gaps), gaps=gaps,
                         heavy=heavy, outlier=outl)
            res = evaluate([dset], "runtime-fast", quiet=True)
            passes += res["verdict"] == "PASS"
            dec += res["hypotheses"]["decode vs llama.cpp"]["status"] == "PASS"
            data, _ = load([dset])
            leg += legacy(data, "runtime-fast", "decode")[3]
        tag = (f"{100 * (lead - 1):3.0f} %" + (" t4" if heavy else "   ") + (" +outlier" if outl else "         ")
               + (" 1 cfg" if len(gaps) == 1 else " 3 cfg"))
        rates[(lead, heavy, outl, len(gaps))] = passes / a.reps
        print(f"  {tag}  {passes / a.reps:6.3f}             {dec / a.reps:6.3f}                {leg / a.reps:6.3f}")
    check(rates[(1.00, False, False, 3)] <= 0.01, "true lead 0 %: no PASS")
    check(rates[(1.03, False, False, 1)] <= ALPHA_STAGE2 + 0.03,
          "true lead = floor (3 %) vs a single config (least favourable null): PASS rate <= alpha")
    check(rates[(1.03, True, False, 1)] <= ALPHA_STAGE2 + 0.03, "same, heavy-tailed t(4) noise: PASS rate <= alpha")
    check(rates[(1.05, False, False, 3)] <= 0.5, "true lead 5 % (below the 10 % design lead): rarely PASS")
    check(rates[(1.10, False, False, 3)] >= 0.8, "true lead 10 %: PASS with about the design power (0.9)")
    check(rates[(1.15, False, False, 3)] >= 0.95, "true lead 15 %: PASS")
    check(rates[(1.15, True, True, 3)] >= 0.8, "15 %, heavy tails and a 50 % outlier run of ours kept: PASS")
    print("\nself-test", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("screen")
    s.add_argument("json", nargs="+")
    s.add_argument("--ours", default="runtime-fast")
    s.add_argument("--out")
    c = sub.add_parser("confirm")
    c.add_argument("json", nargs="+")
    c.add_argument("--ours")
    c.add_argument("--plan")
    c.add_argument("--json-out")
    lg = sub.add_parser("legacy")
    lg.add_argument("json", nargs="+")
    lg.add_argument("--ours", default="runtime-fast")
    b = sub.add_parser("bias")
    b.add_argument("json", nargs="*")
    b.add_argument("--ours", default="runtime-fast")
    pw = sub.add_parser("power")
    pw.add_argument("--json", help="run JSON whose configurations model the legacy rule")
    pw.add_argument("--ours", default="runtime-fast")
    pw.add_argument("--sims", type=int, default=2000)
    st = sub.add_parser("selftest")
    st.add_argument("--rounds", type=int, default=0, help="default: the design R for 4 configs")
    st.add_argument("--reps", type=int, default=100)
    a = p.parse_args()
    if a.cmd == "selftest" and not a.rounds:
        a.rounds = choose_R(4)
    return {"screen": cmd_screen, "confirm": cmd_confirm, "legacy": cmd_legacy, "bias": cmd_bias,
            "power": cmd_power, "selftest": cmd_selftest}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
