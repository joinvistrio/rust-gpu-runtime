#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""GPU baseline: this runtime's ggml-cuda decoder against llama.cpp, on one NVIDIA GPU.

Written for the Colab notebook next to it (rust_gpu_runtime_t4.ipynb), so everything it
prints for the reader is in Portuguese. See README.md for the method.

Usage: colab_bench.py [--work DIR] [--rounds 6] [--reps 5] [--model m]

Every finished step is kept in DIR, so running it again continues where it stopped.
resultado.json and bloco.txt are rewritten after each step; a line "@@bloco" on stdout
tells the notebook to show the block again. Nothing about the user's account is read.
"""

import argparse
import datetime
import hashlib
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SCHEMA = 1

# The commit this runtime pins (tools/ggml-cuda-exec) and the llama.cpp of the CPU rounds.
SOURCES = {
    "ggml": ("https://github.com/ggml-org/ggml", "4b326040f9303c302abf1ab9703261be2286b167"),
    "llama.cpp": ("https://github.com/ggml-org/llama.cpp", "6a72ead8115d17ffe8d37bd32d49cd1135548f96"),
}
MIN_RUST = (1, 88)

# name -> (label in the block, harness arguments, extra environment)
OURS = {
    "ours": "nosso",
    "ours-newggml": "nosso+ggml novo",
}
LLAMA = {
    "llama fa f16": (["--kv", "f16", "--fa", "on"], {}),
    "llama fa f32": (["--kv", "f32", "--fa", "on"], {}),
    "llama f16": (["--kv", "f16", "--fa", "off"], {}),
    "llama f32": (["--kv", "f32", "--fa", "off"], {}),  # F32 arithmetic everywhere, like ours
    "llama fa nograph": (["--kv", "f16", "--fa", "on"], {"GGML_CUDA_DISABLE_GRAPHS": "1"}),
    "llama fa opt": (["--kv", "f16", "--fa", "on"], {"GGML_CUDA_GRAPH_OPT": "1"}),
}
STRICT = "llama f32"


class StepError(Exception):
    pass


def say(text):
    print(text, flush=True)


def tail(path, lines=25):
    try:
        return "\n".join(Path(path).read_text(errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


def run(cmd, log, cwd=None, env=None, progress=False):
    """Runs cmd with its output in a log file; shows CMake's percentages if asked."""
    cmd = [str(c) for c in cmd]
    shown = -10
    with open(log, "a") as f:
        f.write("+ " + " ".join(cmd) + "\n")
        f.flush()
        p = subprocess.Popen(cmd, cwd=cwd, env={**os.environ, **(env or {})}, text=True, errors="replace",
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            for line in p.stdout:
                f.write(line)
                m = re.match(r"\[\s*(\d+)%\]", line) if progress else None
                if m and int(m.group(1)) >= shown + 10:
                    shown = int(m.group(1)) // 10 * 10
                    say(f"      {shown}%")
            code = p.wait()
        except BaseException:
            p.kill()
            raise
    if code != 0:
        raise StepError(f"{Path(cmd[0]).name} saiu com código {code}\n{tail(log)}")


def capture(cmd, env=None):
    try:
        r = subprocess.run([str(c) for c in cmd], text=True, capture_output=True, env={**os.environ, **(env or {})})
    except OSError:
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


def json_output(cmd, log, env=None):
    """Runs a harness that prints one JSON object on its last stdout line."""
    cmd = [str(c) for c in cmd]
    r = subprocess.run(cmd, text=True, capture_output=True, env={**os.environ, **(env or {})})
    with open(log, "a") as f:
        f.write("+ " + " ".join(cmd) + "\n" + r.stderr + r.stdout)
    if r.returncode != 0 or not r.stdout.strip():
        raise StepError(f"{Path(cmd[0]).name} saiu com código {r.returncode}\n{(r.stderr or r.stdout)[-1200:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


# ----------------------------------------------------------------------------
# Environment and builds


def gpu_info():
    fields = ["name", "driver_version", "compute_cap", "memory.total"]
    line = capture(["nvidia-smi", "--id=0", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"])
    values = [v.strip() for v in line.split(",")]
    if len(values) != len(fields) or not re.fullmatch(r"\d+\.\d+", values[2]):
        return None
    return dict(zip(["name", "driver", "compute_cap", "memory_mib"], values))


def gpu_state():
    """Clocks and temperature after a run: a throttled T4 explains a slow round."""
    keys = ["clocks.sm", "clocks.mem", "temperature.gpu", "power.draw"]
    line = capture(["nvidia-smi", "--id=0", "--query-gpu=" + ",".join(keys), "--format=csv,noheader,nounits"])
    values = [v.strip() for v in line.split(",")]
    return dict(zip(keys, values)) if len(values) == len(keys) else {}


def environment():
    for d in ("/usr/local/cuda/bin", str(Path.home() / ".cargo/bin")):
        if Path(d).is_dir() and d not in os.environ["PATH"].split(":"):
            os.environ["PATH"] = d + ":" + os.environ["PATH"]
    libs = os.environ.get("LD_LIBRARY_PATH", "")
    if Path("/usr/lib64-nvidia").is_dir() and "/usr/lib64-nvidia" not in libs.split(":"):
        os.environ["LD_LIBRARY_PATH"] = "/usr/lib64-nvidia" + (":" + libs if libs else "")
    gpu = gpu_info()
    if not gpu:
        raise StepError("Nenhuma GPU NVIDIA nesta sessão do Colab.")
    nvcc = re.search(r"release (\d+\.\d+)", capture(["nvcc", "--version"]))
    if not nvcc:
        raise StepError("Esta máquina tem GPU, mas não tem o compilador da NVIDIA (nvcc).")
    cpu = re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text())
    return {
        "gpu": gpu,
        "cuda": nvcc.group(1),
        "cpus": os.cpu_count(),
        "cpu": cpu.group(1).strip() if cpu else "?",
        "gcc": capture(["gcc", "-dumpfullversion"]),
        "cmake": (capture(["cmake", "--version"]).split() + ["?"] * 3)[2],
    }


def rust_version():
    m = re.match(r"cargo (\d+)\.(\d+)", capture(["cargo", "--version"]))
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def ensure_rust(work, log):
    if rust_version() >= MIN_RUST:
        return
    installer = work / "rustup-init.sh"
    run(["curl", "--proto", "=https", "--tlsv1.2", "-sSf", "https://sh.rustup.rs", "-o", installer], log)
    run(["sh", installer, "-y", "--profile", "minimal", "--default-toolchain", "stable"], log)
    cargo = str(Path.home() / ".cargo/bin")
    os.environ["PATH"] = cargo + ":" + os.environ["PATH"]
    if rust_version() < MIN_RUST:
        raise StepError("O Rust não ficou disponível depois da instalação.\n" + tail(log))


def fetch(name, work, log):
    url, sha = SOURCES[name]
    path = work / "src" / name
    if capture(["git", "-C", path, "rev-parse", "HEAD"]) == sha and (path / ".completo").exists():
        return path
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    run(["git", "init", "-q", path], log)
    run(["git", "-C", path, "fetch", "-q", "--depth", "1", url, sha], log)
    run(["git", "-C", path, "checkout", "-q", "FETCH_HEAD"], log)
    if capture(["git", "-C", path, "rev-parse", "HEAD"]) != sha:
        raise StepError(f"{name}: o código baixado não é o commit {sha[:12]}")
    (path / ".completo").touch()
    return path


def built(marker, *inputs):
    """True if `marker` was written for these inputs. Paths count by content, so a fix
    pulled into the same Colab session rebuilds only what it touches."""
    h = hashlib.sha256()
    for i in inputs:
        h.update(i.read_bytes() if isinstance(i, Path) else str(i).encode())
        h.update(b"\0")
    built.key = h.hexdigest()
    try:
        return marker.read_text() == built.key
    except OSError:
        return False


def build_llama(work, src, arch, log):
    """llama.cpp with its GPU defaults (flash attention kernels and CUDA graphs on)."""
    build = work / "llama-build"
    harness = work / "bin/llama-bench-gpu"
    if not built(build / ".completo", src / "CMakeLists.txt", arch):
        key = built.key
        build_llama_library(build, src, arch, log)
        (build / ".completo").write_text(key)
    harness.parent.mkdir(exist_ok=True)
    source = HERE.parent / "llamacpp/bench.cpp"
    marker = harness.with_suffix(".completo")
    if not (built(marker, source, arch) and harness.exists()):
        libs = build / "bin"
        run(["g++", "-std=c++17", "-O3", f'-DLLAMA_COMMIT_STR="{SOURCES["llama.cpp"][1][:12]}"',
             f"-I{src / 'include'}", f"-I{src / 'ggml/include'}", source, "-o", harness,
             f"-L{libs}", "-lllama", "-lggml", "-lggml-cpu", "-lggml-base", f"-Wl,-rpath,{libs}"], log)
        marker.write_text(built.key)
    return harness


def build_llama_library(build, src, arch, log):
    run(["cmake", "-S", src, "-B", build, "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=ON",
         f"-DCMAKE_CUDA_ARCHITECTURES={arch}", "-DGGML_CUDA_NCCL=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF",
         "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_TOOLS=OFF",
         "-DLLAMA_BUILD_SERVER=OFF", "-DLLAMA_BUILD_APP=OFF", "-DLLAMA_BUILD_COMMON=OFF"], log)
    run(["cmake", "--build", build, "--target", "llama", "--parallel", os.cpu_count()], log, progress=True)


def build_ours(work, src, arch, log):
    """The runtime exactly as it ships: tools/ggml-cuda-exec/build.py plus the cargo feature."""
    native = work / "ours-native"
    binary = work / "bin/gpu_bench"
    tool = REPO / "tools/ggml-cuda-exec"
    if not built(native / ".completo", tool / "bridge.c", tool / "build.py", arch):
        key = built.key
        shutil.rmtree(native, ignore_errors=True)
        run([sys.executable, tool / "build.py", "--source", src, "--output", native,
             "--cuda-arch", arch, "--jobs", os.cpu_count()], log, progress=True)
        (native / ".completo").write_text(key)
    target = work / "cargo-target"
    run(["cargo", "build", "--release", "--locked", "-p", "backend-nvidia", "--features", "ggml-cuda-exec",
         "--example", "gpu_bench"], log, cwd=REPO,
        env={"GGML_CUDA_EXEC_DIR": str(native), "CARGO_TARGET_DIR": str(target)})
    binary.parent.mkdir(exist_ok=True)
    shutil.copy2(target / "release/examples/gpu_bench", binary)
    return binary


def build_bridge_on_llama_ggml(work, src, log):
    """The same bridge on llama.cpp's own ggml build: separates the age and the build flags
    of our pinned ggml from what our own code costs. Optional."""
    out = work / "ours-newggml"
    libs = work / "llama-build/bin"
    out.mkdir(exist_ok=True)
    run(["cc", "-std=c11", "-O2", "-fPIC", "-shared", f"-I{src / 'ggml/include'}",
         REPO / "tools/ggml-cuda-exec/bridge.c", f"-L{libs}", "-lggml", "-lggml-base", "-lggml-cuda", "-lm",
         "-o", out / "libggml_cuda_exec.so"], log)
    inherited = os.environ.get("LD_LIBRARY_PATH", "")
    return {"LD_LIBRARY_PATH": f"{out}:{libs}" + (":" + inherited if inherited else "")}


def make_model(work, kind, llama_src, log):
    directory, gguf = work / "models" / kind, work / "models" / f"{kind}.gguf"
    if not (work / "models" / f".{kind}-completo").exists():
        run([sys.executable, REPO / "tools/bench_model.py", kind, directory], log)
        run([sys.executable, REPO / "benchmarks/compare/llamacpp/convert_gguf.py", directory, gguf], log,
            env={"LLAMA_CPP_DIR": str(llama_src)})
        (work / "models" / f".{kind}-completo").touch()
    return directory, gguf


# ----------------------------------------------------------------------------
# Result


def summarize(state):
    """Medians per configuration and per-round ratios of ours to the best llama.cpp."""
    by_config = {}
    for r in state["runs"]:
        by_config.setdefault(r["config"], {})[r["round"]] = r
    table = {
        name: {m: statistics.median(r[m] for r in rounds.values()) for m in ("prefill", "decode")}
        for name, rounds in by_config.items()
    }
    out = {"table": table, "ratios": {}}
    for metric in ("prefill", "decode"):
        rivals = [n for n in table if n in LLAMA]
        if "ours" not in table or not rivals:
            continue
        best = max(rivals, key=lambda n: table[n][metric])
        for kind, rival in (("best", best), ("strict", STRICT)):
            shared = sorted(set(by_config["ours"]) & set(by_config.get(rival, {})))
            values = [by_config["ours"][i][metric] / by_config[rival][i][metric] for i in shared]
            if values:
                out["ratios"][f"{metric}_{kind}"] = {
                    "rival": rival, "median": statistics.median(values), "min": min(values), "max": max(values),
                }
    return out


def shares(ops, keep=6):
    total = sum(v["ms"] for v in ops.values()) or 1.0
    ranked = sorted(ops.items(), key=lambda kv: -kv[1]["ms"])[:keep]
    return ", ".join(f"{name.replace('MUL_MAT ', 'mm:')} {100 * v['ms'] / total:.0f}%" for name, v in ranked)


def block(state):
    env = state.get("environment", {})
    gpu = env.get("gpu", {})
    lines = [f"RGR-GPU v{SCHEMA} {state['date']} {state['commit'][:10]} {'completo' if state.get('done') else 'PARCIAL'}"]
    if gpu:
        lines.append(f"{gpu['name']}, driver {gpu['driver']}, CUDA {env['cuda']}, {env['cpus']} CPUs")
    summary = summarize(state)
    if summary["table"]:
        rounds = len({r["round"] for r in state["runs"]})
        lines += [f"modelo {state['model']} F32, 128+128 tokens, {rounds} rodadas", f"{'tok/s':<17}{'prefill':>9}{'decode':>9}"]
        for name in [*OURS, *LLAMA]:
            if name in summary["table"]:
                t = summary["table"][name]
                lines.append(f"{OURS.get(name, name):<17}{t['prefill']:>9.0f}{t['decode']:>9.1f}")
        for kind, title in (("best", "nosso/melhor llama"), ("strict", "nosso/llama F32")):
            parts = [f"{m} {r['median']:.2f}x ({r['min']:.2f}-{r['max']:.2f})"
                     for m in ("prefill", "decode") if (r := summary["ratios"].get(f"{m}_{kind}"))]
            if parts:
                lines.append(f"{title}: " + ", ".join(parts))
    if p := state.get("profile"):
        for m in ("prefill", "decode"):
            lines.append(f"ms {m}: " + ", ".join(f"{k} {v:.3f}" for k, v in p[m]["phases_ms"].items()))
            lines.append(f"nós {m}: " + shares(p[f"{m}_by_node"]["ops_ms"]))
    if c := state.get("ceiling"):
        lines.append("só matmul: " + ", ".join(f"{k} {v:.4g}" for k, v in c.items()))
    if a := state.get("accuracy"):
        lines.append("precisão: " + ", ".join(f"{k} {v}" for k, v in a.items()))
    for step, error in state.get("errors", {}).items():
        lines.append(f"erro em {step}: {error.strip().splitlines()[0][:160]}")
        last = error.strip().splitlines()[1:]
        interesting = [x for x in last if re.search(r"error|fatal|abort", x, re.I)][:3]
        lines += ["  " + x.strip()[:160] for x in interesting or last[-2:]]
    return "\n".join(lines)


class State:
    def __init__(self, work, commit, model, protocol):
        self.path, self.text = work / "resultado.json", work / "bloco.txt"
        key = {"schema": SCHEMA, "commit": commit, "model": model, "protocol": protocol}
        self.data = {**key, "date": datetime.date.today().isoformat(), "runs": [], "errors": {}}
        try:
            old = json.loads(self.path.read_text())
            if all(old.get(k) == v for k, v in key.items()):
                self.data = {**old, "errors": {}, "done": False}
        except (OSError, ValueError):
            pass

    def save(self, show=True):
        for path, text in ((self.path, json.dumps(self.data, indent=1)), (self.text, block(self.data) + "\n")):
            tmp = path.with_suffix(".tmp")
            tmp.write_text(text)
            tmp.replace(path)
        if show:
            say("@@bloco")


# ----------------------------------------------------------------------------
# Measurement


def orders(names, rounds, seed=1):
    """Round orders from a Williams design (every configuration follows every other equally often)."""
    n = len(names)
    first = [0]
    for i in range(1, n):
        first.append((i + 1) // 2 if i % 2 else n - i // 2)
    square = [[(x + r) % n for x in first] for r in range(n)]
    if n % 2:
        square += [row[::-1] for row in square]
    rng = random.Random(seed)
    rng.shuffle(square)
    labels = names[:]
    rng.shuffle(labels)
    return [[labels[x] for x in square[r % len(square)]] for r in range(rounds)]


def measure(state, commands, rounds, log):
    done = {(r["round"], r["config"]) for r in state.data["runs"]}
    broken = {}
    for i, order in enumerate(orders(list(commands), rounds)):
        for name in order:
            if (i, name) in done or name in broken:
                continue
            cmd, env = commands[name]
            try:
                r = json_output(cmd, log, env)
            except StepError as e:
                if name == "ours":
                    raise
                broken[name] = str(e)
                state.data["errors"][name] = str(e)
                continue
            state.data["runs"].append({
                "round": i, "config": name,
                "prefill": r["median_prefill_tok_s"], "decode": r["median_decode_tok_s"],
                "prefill_samples": r["prefill_tok_s"], "decode_samples": r["decode_tok_s"],
                "generated": r["generated"], "gpu": gpu_state(),
            })
            state.save(show=False)
        say(f"      rodada {i + 1} de {rounds}")
        state.save()


def accuracy(state, model_dir, dumps, log):
    """Last-prompt-token logits against the FP64 oracle (benchmarks/compare/accuracy.py)."""
    out = {}
    for tier, names in (("f32", ["ours", STRICT]), ("f16kv", ["llama fa f16"])):
        present = [n for n in names if n in dumps]
        cmd = [sys.executable, "-I", HERE.parent / "accuracy.py", model_dir,
               *[f"{n.replace(' ', '_')}={dumps[n]}" for n in present], "--tier", tier, "--threads", os.cpu_count()]
        r = subprocess.run([str(c) for c in cmd], text=True, capture_output=True)
        with open(log, "a") as f:
            f.write(r.stdout + r.stderr)
        for n in present:
            m = re.search(rf"^{re.escape(n.replace(' ', '_'))}\s.*err/std=(\S+).*\s(PASS|FAIL)\s*$", r.stdout, re.M)
            out[OURS.get(n, n)] = f"{m.group(1)} {'ok' if m.group(2) == 'PASS' else 'FORA'}" if m else "sem resultado"
    state.data["accuracy"] = out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=Path("/content/rgr"))
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--model", choices=["s", "m"], default="m")
    a = p.parse_args()
    work = a.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    logs = work / "logs"
    logs.mkdir(exist_ok=True)
    commit = capture(["git", "-C", REPO, "rev-parse", "HEAD"]) or "desconhecido"
    protocol = {"prompt": 128, "gen": 128, "warmup": 2, "reps": a.reps, "rounds": a.rounds}
    state = State(work, commit, a.model, protocol)
    start = time.monotonic()
    current = "preparo"

    def step(number, name, text):
        nonlocal current
        current = name
        say(f"[{(time.monotonic() - start) / 60:4.1f} min] {number}/7 {text}")

    try:
        step(1, "preparo", "Conferindo a GPU e as ferramentas")
        state.data["environment"] = environment()
        arch = state.data["environment"]["gpu"]["compute_cap"].replace(".", "")
        say(f"      {state.data['environment']['gpu']['name']}")
        ensure_rust(work, logs / "rust.log")
        state.data["environment"]["cargo"] = ".".join(map(str, rust_version()))
        ggml = fetch("ggml", work, logs / "fontes.log")
        llama = fetch("llama.cpp", work, logs / "fontes.log")

        step(2, "compilar o nosso", "Compilando o nosso runtime (demora)")
        gpu_bench = build_ours(work, ggml, arch, logs / "nosso.log")
        step(3, "compilar o llama.cpp", "Compilando o llama.cpp (demora)")
        rival = build_llama(work, llama, arch, logs / "llama.log")

        step(4, "modelo", "Gerando o modelo de teste")
        model_dir, gguf = make_model(work, a.model, llama, logs / "modelo.log")
        common = ["--warmup", 2, "--reps", a.reps, "--prompt", 128, "--gen", 128]
        dump = work / "logits"
        dump.mkdir(exist_ok=True)
        ours_cmd = [gpu_bench, "--model", model_dir, *common]
        dumps = {"ours": dump / "ours.f32", **{n: dump / (n.replace(" ", "_") + ".f32") for n in LLAMA}}
        commands = {"ours": ([*ours_cmd, "--dump-logits", dumps["ours"]], {})}
        try:
            env = build_bridge_on_llama_ggml(work, llama, logs / "nosso-ggml-novo.log")
            commands["ours-newggml"] = (ours_cmd, env)
        except StepError as e:
            state.data["errors"]["ours-newggml"] = str(e)
        for name, (args, env) in LLAMA.items():
            commands[name] = ([rival, gguf, "--ngl", 99, "--threads", 1, *common, *args,
                               "--dump-logits", dumps[name]], env)

        step(5, "medição", "Medindo os dois, em rodadas alternadas")
        measure(state, commands, a.rounds, logs / "medicao.log")

        step(6, "perfil", "Vendo onde o tempo da GPU é gasto")
        try:
            state.data["profile"] = json_output([*ours_cmd, "--profile"], logs / "perfil.log")
        except StepError as e:
            state.data["errors"]["perfil"] = str(e)
        try:
            state.data["ceiling"] = json_output(
                [sys.executable, HERE / "gpu_ceiling.py", model_dir / "config.json"], logs / "teto.log")
        except StepError as e:
            state.data["errors"]["teto"] = str(e)
        state.save()

        step(7, "precisão", "Conferindo se as respostas estão certas")
        accuracy(state, model_dir, {n: d for n, d in dumps.items() if d.exists()}, logs / "precisao.log")
        state.data["done"] = True
        state.save()
        say(f"[{(time.monotonic() - start) / 60:4.1f} min] Pronto")
    except StepError as e:
        state.data["errors"][current] = str(e)
        state.save()
        say(f"Parou em: {current}\n{e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
