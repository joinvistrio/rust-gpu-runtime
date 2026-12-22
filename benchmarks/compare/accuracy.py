#!/usr/bin/env python3
"""Accuracy gate for the competitive CPU benchmark (see PROTOCOL.md).

Computes an FP64 NumPy oracle for the protocol prompt (128 tokens,
token[i] = (i*7+1) % vocab, positions 0..127) on a tiny_decoder artifact and
compares engines' last-prompt-token logits (raw little-endian f32 files) and,
optionally, their greedy continuations against it. The tolerance and its
derivation are in docs/fast-cpu-numerics.md.

Examples (run from the repository root):

  python3 -I benchmarks/compare/accuracy.py /home/claude/bench-models/m \\
      runtime-fast=/tmp/fast.logits llama.cpp=/tmp/llama.logits

  python3 -I benchmarks/compare/accuracy.py /home/claude/bench-models/m \\
      --greedy 32 --generated runtime-fast=/tmp/fast.json llama.cpp=/tmp/llama.json

  python3 -I benchmarks/compare/accuracy.py /home/claude/bench-models/s --self-test
  python3 -I benchmarks/compare/accuracy.py /home/claude/bench-models/s --emulate all

Put NAME=PATH logits arguments before options that take lists (--generated,
--emulate). Gate: max |engine - oracle| <= tier * std(oracle logits), argmax
equal unless the oracle's top-2 gap is <= 2 * tolerance; greedy tokens equal
until a divergence the tolerance can explain, then consistent with the oracle
evaluated on the engine's own tokens. --emulate results are informative only.

Exit status: 0 if every engine passes, 1 if any fails, 2 on usage/input errors.
Oracle results are cached as <models root>/oracle-cache/<sha256>.npz, where the
models root is the parent of the model directory.

Development tool only; not linked into the Rust runtime.
"""

import argparse
import hashlib
import json
import os
import struct
import sys
import time
from pathlib import Path

PROMPT_LEN = 128
CACHE_VERSION = 2
# Gate tolerances on max |logit error|, as a multiple of the standard deviation
# of the oracle's last-token logits (docs/fast-cpu-numerics.md, "Tolerance").
# f32:   F32 compute with an F32 KV cache. Correct F32 engines (llama.cpp, candle,
#        emulations) measure 1.4e-6 to 7.1e-6 at the protocol prompt (<= 1.1e-5 at
#        decode positions up to 255); any 16-bit storage step in the attention or
#        residual path measures >= 4.5e-4. 5e-5 leaves 7-9x margin on both sides.
# f16kv: F32 compute with an IEEE half K/V cache (llama.cpp default). Measured
#        4.7e-4 to 6.4e-4; 5e-3 leaves ~8x margin. Results gated at this tier
#        must record the KV dtype and are not "F32 compute" results.
TIERS = {
    "f32": 5e-5,
    "f16kv": 5e-3,
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model_dir", type=Path)
    p.add_argument("logits", nargs="*", metavar="NAME=PATH", help="raw f32 LE last-prompt-token logits")
    p.add_argument("--tier", choices=sorted(TIERS), default="f32",
                   help="tolerance tier (default f32; use f16kv only for engines run with a 16-bit KV cache)")
    p.add_argument("--rtol-std", type=float, help="override: tolerance as a multiple of the oracle logit std")
    p.add_argument("--greedy", type=int, default=0, metavar="N", help="compute the oracle's first N greedy tokens")
    p.add_argument("--generated", nargs="*", default=[], metavar="NAME=JSON",
                   help="benchmark JSON outputs with a 'generated' token list to compare against the oracle")
    p.add_argument("--self-test", action="store_true",
                   help="check the gate with oracle logits perturbed by noise below/above the tolerance")
    p.add_argument("--emulate", nargs="*", metavar="MODE",
                   help="run emulated low-precision forwards and gate them: "
                        "f32 f32-ropef32 f32-ggmlrope f32-f16kv f32-rsqrt12, 'all' (those), or the slow f32-seqdot")
    p.add_argument("--threads", type=int, default=2, help="BLAS threads (default 2; the CPU is shared)")
    p.add_argument("--no-cache", action="store_true", help="recompute the oracle even if a cache entry exists")
    p.add_argument("--json", action="store_true", help="also print a JSON summary on the last line")
    return p.parse_args()


ARGS = parse_args()
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = str(ARGS.threads)
import numpy as np  # noqa: E402  (thread count must be set before import)


# ----------------------------------------------------------------------------
# Artifact loading


def die(message):
    print(f"error: {message}", file=sys.stderr)
    sys.exit(2)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def load_model(model_dir):
    config = json.loads((model_dir / "config.json").read_text())
    if config.get("architecture") != "tiny_decoder":
        die(f"unsupported architecture {config.get('architecture')!r}")
    path = model_dir / "model.safetensors"
    with open(path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))
    raw = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + header_len)
    weights = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if meta["dtype"] != "F32":
            die(f"{name}: dtype {meta['dtype']} is not F32")
        start, end = meta["data_offsets"]
        weights[name] = np.frombuffer(raw[start:end], dtype="<f4").reshape(meta["shape"])
    return config, weights


def prompt(config):
    return [(i * 7 + 1) % config["vocab_size"] for i in range(PROMPT_LEN)]


# ----------------------------------------------------------------------------
# Decoder (FP64 oracle, plus optional low-precision emulations)


class Precision:
    """dtype of activations/matmuls, KV-cache storage, RoPE table construction."""

    def __init__(self, name="f64", dtype=np.float64, kv=None, rope="f64", rsqrt_bits=None, seqdot=False):
        self.name, self.dtype, self.kv, self.rope, self.rsqrt_bits = name, dtype, kv or dtype, rope, rsqrt_bits
        self.seqdot = seqdot

    def mm(self, x, w):
        """x @ w.T; seqdot emulates a naive left-to-right, non-FMA f32 dot product (worst realistic order)."""
        if not self.seqdot:
            return x @ w.T
        out = np.empty((x.shape[0], w.shape[0]), dtype=self.dtype)
        rows = max(1, (1 << 24) // (w.shape[0] * w.shape[1]))
        for i in range(0, x.shape[0], rows):
            prod = x[i:i + rows, None, :] * w[None, :, :]
            out[i:i + rows] = np.add.accumulate(prod, axis=-1, dtype=self.dtype)[..., -1]
        return out


EMULATIONS = {
    # Plain F32 engine: f32 storage, BLAS sgemm (blocked FMA accumulation),
    # RoPE cos/sin computed from f64 angles and rounded to f32.
    "f32": Precision("f32", np.float32),
    # candle-transformers style: inv_freq = 1/theta^(2j/d) and angle = pos*inv_freq in f32.
    "f32-ropef32": Precision("f32-ropef32", np.float32, rope="f32"),
    # ggml style: theta_scale = theta^(-2/d) in f32, angle_j = pos*theta_scale^j by repeated f32 multiply.
    "f32-ggmlrope": Precision("f32-ggmlrope", np.float32, rope="ggml"),
    # llama.cpp default KV cache: K and V stored as IEEE half.
    "f32-f16kv": Precision("f32-f16kv", np.float32, kv=np.float16),
    # Risky choice: 12-bit hardware reciprocal sqrt estimate in RMSNorm without a Newton step.
    "f32-rsqrt12": Precision("f32-rsqrt12", np.float32, rsqrt_bits=12),
    # Worst realistic accumulation order: sequential, separate multiply and add (slow; not in 'all').
    "f32-seqdot": Precision("f32-seqdot", np.float32, seqdot=True),
}
SLOW_EMULATIONS = {"f32-seqdot"}


def rope_tables(positions, dim, theta, prec):
    half = dim // 2
    pos = np.asarray(positions)
    if prec.rope == "f64" or prec.dtype == np.float64:
        inv = theta ** (-np.arange(0, dim, 2, dtype=np.float64) / dim)
        angle = pos[:, None].astype(np.float64) * inv[None, :]
        return np.cos(angle).astype(prec.dtype), np.sin(angle).astype(prec.dtype)
    f32 = np.float32
    if prec.rope == "f32":
        exponent = np.arange(0, dim, 2, dtype=f32) / f32(dim)
        inv = (f32(1) / np.power(f32(theta), exponent, dtype=f32)).astype(f32)
        angle = pos[:, None].astype(f32) * inv[None, :]
    elif prec.rope == "ggml":
        scale = np.power(f32(theta), f32(-2.0) / f32(dim), dtype=f32)
        angle = np.empty((len(pos), half), dtype=f32)
        cur = pos.astype(f32)
        for j in range(half):
            angle[:, j] = cur
            cur = (cur * scale).astype(f32)
    else:
        raise ValueError(prec.rope)
    return np.cos(angle, dtype=f32), np.sin(angle, dtype=f32)


def apply_rope(x, cos, sin):
    # x: (n, heads, dim); adjacent pairs (2j, 2j+1).
    even, odd = x[..., 0::2], x[..., 1::2]
    c, s = cos[:, None, :], sin[:, None, :]
    out = np.empty_like(x)
    out[..., 0::2] = even * c - odd * s
    out[..., 1::2] = even * s + odd * c
    return out


def rms_norm(x, weight, eps, prec):
    ms = np.mean(x * x, axis=-1, keepdims=True, dtype=prec.dtype)
    if prec.rsqrt_bits:
        r = (1.0 / np.sqrt(ms.astype(np.float64) + eps))
        m, e = np.frexp(r)
        q = 2.0 ** prec.rsqrt_bits
        r = np.ldexp(np.round(m * q) / q, e)  # estimate with ~2^-bits relative error
        return (x * r.astype(prec.dtype)) * weight
    return (x / np.sqrt(ms + prec.dtype(eps))) * weight


class Decoder:
    def __init__(self, config, weights, prec):
        self.c, self.prec = config, prec
        self.w = {k: np.ascontiguousarray(v, dtype=prec.dtype) for k, v in weights.items()}
        self.heads = config["num_heads"]
        self.dim = config["hidden_size"] // self.heads
        self.reset()

    def reset(self):
        self.k = [None] * self.c["num_layers"]
        self.v = [None] * self.c["num_layers"]
        self.length = 0

    def forward(self, tokens, positions):
        """Append tokens at positions; return logits of the last token (dtype float64)."""
        c, prec, dt = self.c, self.prec, self.prec.dtype
        n, H, D = len(tokens), self.heads, self.dim
        eps = c["rms_norm_eps"]
        cos, sin = rope_tables(positions, D, c["rope_theta"], prec)
        x = self.w["token_embedding.weight"][np.asarray(tokens)].copy()
        prefix = self.length
        total = prefix + n
        # Causal mask: query t (absolute prefix+t) may attend to keys 0..prefix+t.
        mask = np.arange(total)[None, :] <= (prefix + np.arange(n))[:, None]
        scale = dt(1.0 / np.sqrt(D))
        for layer in range(c["num_layers"]):
            w = lambda name: self.w[f"layers.{layer}.{name}.weight"]  # noqa: E731
            h = rms_norm(x, w("attention_norm"), eps, prec)
            q = apply_rope(prec.mm(h, w("q_proj")).reshape(n, H, D), cos, sin)
            k = apply_rope(prec.mm(h, w("k_proj")).reshape(n, H, D), cos, sin).astype(prec.kv)
            v = prec.mm(h, w("v_proj")).reshape(n, H, D).astype(prec.kv)
            if prefix:
                k = np.concatenate([self.k[layer], k])
                v = np.concatenate([self.v[layer], v])
            self.k[layer], self.v[layer] = k, v
            kk = k.astype(dt).transpose(1, 2, 0)  # (H, D, T)
            vv = v.astype(dt).transpose(1, 0, 2)  # (H, T, D)
            scores = (q.transpose(1, 0, 2) @ kk) * scale  # (H, n, T)
            scores = np.where(mask[None], scores, dt(-np.inf))
            p = np.exp(scores - scores.max(axis=-1, keepdims=True))
            p /= p.sum(axis=-1, keepdims=True)
            attn = (p @ vv).transpose(1, 0, 2).reshape(n, H * D)
            x = x + prec.mm(attn, w("o_proj"))
            h = rms_norm(x, w("ffn_norm"), eps, prec)
            gate = prec.mm(h, w("gate_proj"))
            up = prec.mm(h, w("up_proj"))
            with np.errstate(over="ignore"):
                act = gate / (dt(1) + np.exp(-gate)) * up
            x = x + prec.mm(act, w("down_proj"))
        self.length = total
        last = rms_norm(x[-1:], self.w["final_norm.weight"], eps, prec)
        return prec.mm(last, self.w["lm_head.weight"])[0].astype(np.float64)


def top2(logits):
    order = np.argsort(-logits, kind="stable")  # ties: lowest index first
    return int(order[0]), int(order[1]), float(logits[order[0]] - logits[order[1]])


def run_greedy(dec, tokens, steps):
    """Prefill then greedy-decode; returns (tokens, top-2 gaps, runner-ups, last-prompt logits, per-step logits)."""
    dec.reset()
    logits = dec.forward(tokens, list(range(len(tokens))))
    prompt_logits = logits
    out, gaps, seconds, steps_logits = [], [], [], []
    for step in range(steps):
        a, b, gap = top2(logits)
        out.append(a)
        gaps.append(gap)
        seconds.append(b)
        steps_logits.append(logits)
        if step + 1 < steps:
            logits = dec.forward([a], [len(tokens) + step])
    return out, gaps, seconds, prompt_logits, np.array(steps_logits)


# ----------------------------------------------------------------------------
# Oracle with cache


def oracle(model_dir, config, weights, greedy):
    sha_path = model_dir / "model.safetensors"
    t0 = time.time()
    sha = sha256_file(sha_path)
    sidecar = model_dir / "model.sha256"
    if sidecar.exists() and sidecar.read_text().split()[0] != sha:
        print(f"warning: {sidecar} does not match the artifact ({sha})", file=sys.stderr)
    cache_dir = model_dir.resolve().parent / "oracle-cache"
    cache = cache_dir / f"{sha}.npz"
    if cache.exists() and not ARGS.no_cache:
        d = np.load(cache)
        if int(d["version"]) == CACHE_VERSION and len(d["greedy"]) >= greedy:
            return sha, dict(logits=d["logits"], greedy=d["greedy"].tolist(), gaps=d["gaps"].tolist(),
                             second=d["second"].tolist(), steps=d["steps"], cached=str(cache))
    dec = Decoder(config, weights, Precision())
    steps = max(greedy, 1)
    out, gaps, second, logits, step_logits = run_greedy(dec, prompt(config), steps)
    elapsed = time.time() - t0
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp.npz")
    np.savez(tmp, version=CACHE_VERSION, sha256=sha, logits=logits, greedy=np.array(out),
             gaps=np.array(gaps), second=np.array(second), steps=step_logits)
    os.replace(tmp, cache)
    print(f"oracle computed in {elapsed:.1f}s, cached at {cache}", file=sys.stderr)
    return sha, dict(logits=logits, greedy=out, gaps=gaps, second=second, steps=step_logits, cached=None)


# ----------------------------------------------------------------------------
# Comparisons


def compare_logits(name, got, ref, tol_std):
    sigma = float(np.std(ref))
    err = got.astype(np.float64) - ref
    max_abs = float(np.max(np.abs(err)))
    rms = float(np.sqrt(np.mean(err * err)))
    a_ref, b_ref, gap = top2(ref)
    a_got = top2(got.astype(np.float64))[0]
    finite = bool(np.all(np.isfinite(got)))
    tol = tol_std * sigma
    # With max |err| <= tol the argmax is guaranteed only when the oracle's top-2 gap exceeds 2*tol.
    passed = finite and max_abs <= tol and (a_got == a_ref or gap <= 2 * tol)
    return dict(engine=name, max_abs_err=max_abs, rms_err=rms, err_over_std=max_abs / sigma,
                argmax=a_got, oracle_argmax=a_ref, argmax_match=a_got == a_ref,
                tolerance_abs=tol_std * sigma, status="PASS" if passed else "FAIL")


def compare_greedy(name, generated, ref, tol_abs, forced=None):
    """Compare an engine's greedy tokens with the oracle.

    Up to the first divergence the tokens must equal the oracle's greedy tokens.
    A divergence is admissible only where the oracle's margin between its own
    top token and the engine's token is <= 2*tol_abs (an error within tolerance
    could have flipped it). After it, the contexts differ, so if `forced` (a
    callable returning FP64 oracle logits for the engine's own token sequence)
    is given, every later engine token is checked the same way against the
    oracle evaluated on the engine's context.
    """
    n = min(len(generated), len(ref["greedy"]))
    vocab = ref["steps"].shape[1]
    bad = next((i for i, t in enumerate(generated[:n]) if not 0 <= t < vocab), None)
    if bad is not None:
        return dict(engine=name, compared=n, first_divergence=bad, invalid_token=generated[bad], status="FAIL")
    div = next((i for i in range(n) if generated[i] != ref["greedy"][i]), None)
    r = dict(engine=name, compared=n, first_divergence=div)
    if n == 0:
        r["status"] = "FAIL"
        return r
    if div is None:
        r["status"] = "PASS"
        return r
    step = ref["steps"][div]
    margin = float(step.max() - step[generated[div]])
    r.update(engine_token=generated[div], oracle_token=ref["greedy"][div], oracle_runner_up=ref["second"][div],
             oracle_gap=ref["gaps"][div], engine_margin=margin, explained_by_small_gap=margin <= 2 * tol_abs)
    ok = r["explained_by_small_gap"]
    if ok and forced is not None and div + 1 < n:
        margins = forced(generated[:n])
        bad = [j for j in range(div + 1, n) if margins[j] > 2 * tol_abs]
        r.update(after_divergence_checked=n - div - 1, after_divergence_near_ties=sum(
            1 for j in range(div + 1, n) if 0 < margins[j] <= 2 * tol_abs),
            after_divergence_violation=bad[0] if bad else None)
        ok = not bad
    elif ok and div + 1 < n:
        r["after_divergence_checked"] = 0
    r["status"] = "PASS" if ok else "FAIL"
    return r


def forced_margins(make_decoder, config):
    """Oracle margin max(logits) - logits[token] at each step of a given continuation (lazy FP64 decoder)."""
    holder = []

    def run(tokens):
        if not holder:
            holder.append(make_decoder())
        decoder = holder[0]
        p = prompt(config)
        decoder.reset()
        logits = decoder.forward(p, list(range(len(p))))
        margins = []
        for j, t in enumerate(tokens):
            margins.append(float(logits.max() - logits[t]))
            if j + 1 < len(tokens):
                logits = decoder.forward([t], [len(p) + j])
        return margins

    return run


def read_logits(path, vocab):
    if not path.is_file():
        die(f"{path}: no such file")
    data = np.fromfile(path, dtype="<f4")
    if data.size != vocab:
        die(f"{path}: {data.size} values, expected vocab_size={vocab}")
    return data


def split_named(item):
    if "=" not in item:
        die(f"expected NAME=PATH, got {item!r}")
    name, path = item.split("=", 1)
    return name, Path(path)


def fmt_logits(r):
    return (f"{r['engine']:<20} max|err|={r['max_abs_err']:.3e}  rms={r['rms_err']:.3e}  "
            f"err/std={r['err_over_std']:.3e}  argmax={r['argmax']}"
            f"{'' if r['argmax_match'] else ' (oracle ' + str(r['oracle_argmax']) + ')'}  "
            f"tol={r['tolerance_abs']:.3e}  {r['status']}")


def fmt_greedy(r):
    name = r["engine"]
    if "invalid_token" in r:
        return f"{name:<20} greedy: token {r['invalid_token']} at step {r['first_divergence']} is outside the vocabulary  FAIL"
    if r["first_divergence"] is None:
        return f"{name:<20} greedy: {r['compared']} tokens match the oracle  {r['status']}"
    line = (f"{name:<20} greedy: first divergence at step {r['first_divergence']} of {r['compared']} "
            f"(engine {r['engine_token']}, oracle {r['oracle_token']}, runner-up {r['oracle_runner_up']}, "
            f"oracle gap {r['oracle_gap']:.3e}, engine-token margin {r['engine_margin']:.3e}) "
            f"{'explained by small gap' if r['explained_by_small_gap'] else 'NOT explained'}")
    if r.get("after_divergence_checked"):
        v = r["after_divergence_violation"]
        line += (f"; {r['after_divergence_checked']} later tokens checked on the engine's context, "
                 f"{r['after_divergence_near_ties']} near-ties, "
                 f"{'all consistent' if v is None else 'violation at step ' + str(v)}")
    return line + f"  {r['status']}"


def main():
    model_dir = ARGS.model_dir
    config, weights = load_model(model_dir)
    tol_std = ARGS.rtol_std if ARGS.rtol_std is not None else TIERS[ARGS.tier]
    greedy = max(ARGS.greedy, 32 if ARGS.generated else 0)
    sha, ref = oracle(model_dir, config, weights, greedy)
    logits = ref["logits"]
    sigma = float(np.std(logits))
    a, b, gap = top2(logits)
    tol_abs = tol_std * sigma
    print(f"model {model_dir} sha256 {sha[:16]}  vocab {config['vocab_size']}")
    print(f"oracle last-token logits: std {sigma:.4f}  argmax {a}  runner-up {b}  top-2 gap {gap:.4e}"
          f"{'  (cached)' if ref['cached'] else ''}")
    print(f"tier {ARGS.tier}: tolerance max|err| <= {tol_std:g} * std = {tol_abs:.3e}; "
          f"argmax guaranteed when gap > 2*tol = {2 * tol_abs:.3e}")
    if ARGS.greedy:
        g = ref["gaps"][:ARGS.greedy]
        small = [i for i, x in enumerate(g) if x <= 2 * tol_abs]
        print(f"oracle greedy[{ARGS.greedy}]: {ref['greedy'][:ARGS.greedy]}")
        print(f"oracle greedy top-2 gaps: min {min(g):.3e} at step {int(np.argmin(g))}, median {np.median(g):.3e}; "
              f"steps with gap <= 2*tol: {small or 'none'}")
    results = []
    for item in ARGS.logits:
        name, path = split_named(item)
        results.append(compare_logits(name, read_logits(path, config["vocab_size"]), logits, tol_std))
        print(fmt_logits(results[-1]))
    forced = None
    for item in ARGS.generated:
        name, path = split_named(item)
        try:
            gen = json.loads(path.read_text()).get("generated")
        except (OSError, ValueError, AttributeError) as e:
            die(f"{path}: cannot read benchmark JSON ({e})")
        if not isinstance(gen, list):
            die(f"{path}: no 'generated' list")
        if forced is None:
            forced = forced_margins(lambda: Decoder(config, weights, Precision()), config)
        r = compare_greedy(name, [int(t) for t in gen], ref, tol_abs, forced)
        results.append(r)
        print(fmt_greedy(r))
    if ARGS.emulate is not None:
        everything = not ARGS.emulate or "all" in ARGS.emulate
        modes = [m for m in EMULATIONS if m not in SLOW_EMULATIONS] if everything else ARGS.emulate
        for mode in modes:
            if mode not in EMULATIONS:
                die(f"unknown emulation {mode!r}; choose from {', '.join(EMULATIONS)}")
            t0 = time.time()
            dec = Decoder(config, weights, EMULATIONS[mode])
            out, _, _, got, _ = run_greedy(dec, prompt(config), ARGS.greedy or 1)
            r = compare_logits("emu:" + mode, got.astype(np.float32), logits, tol_std)
            r["emulation"] = True  # informative only: excluded from the exit status
            results.append(r)
            line = fmt_logits(r)
            if ARGS.greedy:
                gr = compare_greedy("emu:" + mode, out, ref, tol_abs)
                line += (f"  greedy {gr['compared']} match" if gr["first_divergence"] is None
                         else f"  greedy diverges at {gr['first_divergence']} (gap {gr['oracle_gap']:.2e})")
            print(line + f"  [{time.time() - t0:.1f}s]")
    if ARGS.self_test:
        results.extend(self_test(logits, tol_std, ref, lambda: Decoder(config, weights, Precision()), config))
    if ARGS.json:
        print(json.dumps(dict(model=str(model_dir), sha256=sha, std=sigma, top2_gap=gap, tier=ARGS.tier,
                              rtol_std=tol_std, results=results)))
    return 0 if all(r["status"] == "PASS" for r in results if not r.get("emulation")) else 1


def self_test(logits, tol_std, ref, make_decoder, config):
    """Check the gate's decisions on perturbed oracle outputs with known expected verdicts."""
    rng = np.random.default_rng(12345)
    sigma = float(np.std(logits))
    tol = tol_std * sigma
    a, b, gap = top2(logits)
    cases = []
    print("self-test (expected verdict in brackets):")
    # Dense Gaussian noise scaled so that max |err| is a given multiple of the tolerance.
    for frac, expect in [(0.0, "PASS"), (0.1, "PASS"), (0.5, "PASS"), (0.95, "PASS"), (1.05, "FAIL"), (3.0, "FAIL")]:
        noise = rng.standard_normal(logits.size)
        noise *= frac * tol / np.max(np.abs(noise))
        r = compare_logits(f"noise {frac:.2f}*tol", (logits + noise).astype(np.float32), logits, tol_std)
        cases.append((fmt_logits(r), r["status"], expect))
    # A single-entry spike just above the tolerance must fail (max norm, not rms).
    spike = logits.copy()
    spike[rng.integers(logits.size)] += 1.05 * tol
    r = compare_logits("spike 1.05*tol", spike.astype(np.float32), logits, tol_std)
    cases.append((fmt_logits(r), r["status"], "FAIL"))
    # Swapping the oracle's top two entries changes the argmax.
    swapped = logits.copy()
    swapped[a], swapped[b] = logits[b], logits[a]
    r = compare_logits("swap top-2", swapped.astype(np.float32), logits, tol_std)
    cases.append((fmt_logits(r) + f" (gap {gap:.2e})", r["status"], "FAIL"))
    # A constant shift is a real error for raw logits (the protocol compares logits, not probabilities).
    r = compare_logits("shift 2*tol", (logits + 2 * tol).astype(np.float32), logits, tol_std)
    cases.append((fmt_logits(r), r["status"], "FAIL"))
    # Greedy: exact match passes; replacing the token at the smallest-gap step must fail unless
    # that gap is within 2*tol; a synthetic near-tie divergence passes.
    g = ref["greedy"]
    n = len(g)
    r = compare_greedy("greedy exact", list(g), ref, tol)
    cases.append((fmt_greedy(r), r["status"], "PASS"))
    i = int(np.argmin(ref["gaps"][:n]))
    flipped = list(g)
    flipped[i] = ref["second"][i]
    r = compare_greedy(f"greedy flip@{i}", flipped, ref, tol)
    cases.append((fmt_greedy(r), r["status"], "PASS" if ref["gaps"][i] <= 2 * tol else "FAIL"))
    if ref["gaps"][i] <= 2 * tol and i + 1 < n:
        # The flip is admissible at this tier: the oracle's continuation on the flipped context is
        # consistent; keeping the oracle's original continuation after the flip is not.
        dec = make_decoder()
        p = prompt(config)
        dec.reset()
        lg = dec.forward(p, list(range(len(p))))
        consistent = []
        for j in range(n):
            t = flipped[i] if j == i else top2(lg)[0]
            consistent.append(t)
            if j + 1 < n:
                lg = dec.forward([t], [len(p) + j])
        forced = forced_margins(lambda: dec, config)
        r = compare_greedy(f"greedy flip@{i}+cont", consistent, ref, tol, forced)
        cases.append((fmt_greedy(r), r["status"], "PASS"))
        r = compare_greedy(f"greedy flip@{i}+stale", flipped, ref, tol, forced)
        cases.append((fmt_greedy(r), r["status"], "FAIL"))
    steps = np.zeros((3, 10))
    steps[:, 0] = 1.0
    steps[1, 1] = 1.0 - tol  # near-tie between tokens 0 and 1 at step 1
    fake = dict(greedy=[0, 0, 0], gaps=[1.0, tol, 1.0], second=[1, 1, 1], steps=steps)
    r = compare_greedy("greedy near-tie", [0, 1, 0], fake, tol)
    cases.append((fmt_greedy(r), r["status"], "PASS"))
    r = compare_greedy("greedy large-gap", [0, 0, 1], fake, tol)
    cases.append((fmt_greedy(r), r["status"], "FAIL"))
    ok = True
    for line, got, expect in cases:
        print(f"  {line}  [{expect}]{'' if got == expect else '  <-- UNEXPECTED'}")
        ok &= got == expect
    print(f"self-test {'OK' if ok else 'FAILED'}")
    return [dict(engine="self-test", status="PASS" if ok else "FAIL")]


if __name__ == "__main__":
    sys.exit(main())
