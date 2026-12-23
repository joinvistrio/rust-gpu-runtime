#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Writes rust_gpu_runtime_t4.ipynb: one form cell that clones the repository, runs
colab_bench.py and shows the result with a copy button. Usage: make_notebook.py [OUT]"""

import json
import sys
from pathlib import Path

INTRO = """\
# rust-gpu-runtime × llama.cpp na GPU

1. Toque no botão redondo **▶** logo abaixo de **Medição** e entre com sua conta Google, se ele pedir. Se o Colab avisar que o notebook não é do Google, escolha **Executar assim mesmo**.
2. Deixe esta página aberta até aparecer **Pronto**. Compilar é a parte demorada.
3. Toque em **Copiar resultado** e cole na conversa com o Claude.

A GPU T4 já vem escolhida. O notebook baixa código público (este repositório, ggml, llama.cpp e, se faltar, o Rust) \
só para esta máquina temporária do Colab. Ele não pede senha nem token e não lê nada da sua conta. \
Quando termina bem, ele desliga a máquina para não gastar suas unidades do Colab.
"""

CELL = r'''#@title Medição { display-mode: "form" }
import html, os, shutil, subprocess, sys, time
from pathlib import Path
from IPython.display import HTML, display

REPO = "https://github.com/joinvistrio/rust-gpu-runtime"
REFS = ["claude/gpu-colab-baseline", "main"]
WORK = Path(os.environ.get("RGR_WORK", "/content/rgr"))
SCRIPT = "benchmarks/compare/gpu/colab_bench.py"


def aviso(texto):
    display(HTML(f'<div style="font-size:18px;line-height:1.5;padding:12px;border:2px solid #d93025;'
                 f'border-radius:8px">{texto}</div>'))


def bloco(texto):
    return HTML(f"""
<button id="rgr-b" style="font-size:20px;padding:14px 22px;margin:8px 0;border-radius:8px">Copiar resultado</button>
<textarea id="rgr-t" readonly rows="24" style="width:100%;font:12px monospace;white-space:pre;overflow:auto">{html.escape(texto)}</textarea>
<script>
(() => {{
  const b = document.getElementById("rgr-b"), t = document.getElementById("rgr-t");
  b.onclick = async () => {{
    t.focus(); t.select(); t.setSelectionRange(0, t.value.length);
    let ok = false;
    try {{ ok = document.execCommand("copy"); }} catch (e) {{}}
    if (!ok) {{ try {{ await navigator.clipboard.writeText(t.value); ok = true; }} catch (e) {{}} }}
    b.textContent = ok ? "Copiado ✓" : "Segure o texto abaixo e toque em Copiar";
  }};
}})();
</script>""")


def baixar():
    pasta = WORK / "repo"
    if (pasta / SCRIPT).exists():  # same session: take fixes if there are any, else keep what is here
        subprocess.run(f'git -C "{pasta}" pull -q --ff-only', shell=True, capture_output=True)
        return pasta
    WORK.mkdir(parents=True, exist_ok=True)
    erro = ""
    for ref in REFS:
        shutil.rmtree(pasta, ignore_errors=True)
        r = subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", ref, REPO, str(pasta)],
                           capture_output=True, text=True)
        if r.returncode == 0 and (pasta / SCRIPT).exists():
            return pasta
        erro = r.stderr.strip() or f"{ref} não tem {SCRIPT}"
    raise RuntimeError(erro)


def medir():
    if shutil.which("nvidia-smi") is None or subprocess.run(["nvidia-smi"], capture_output=True).returncode != 0:
        aviso("<b>Esta sessão está sem GPU.</b><br>No menu do Colab, abra <b>Ambiente de execução</b> → "
              "<b>Alterar o tipo de ambiente de execução</b>, escolha <b>T4 GPU</b>, salve e toque no ▶ de novo.<br>"
              "Se a T4 não aparecer, o Colab está sem GPU livre para você agora: tente mais tarde.")
        return
    try:
        pasta = baixar()
    except Exception as e:
        aviso(f"<b>Não consegui baixar o código do GitHub.</b><br>Toque no ▶ de novo.<br><small>{html.escape(str(e))}</small>")
        return
    quadro = display(HTML(""), display_id=True)
    p = subprocess.Popen([sys.executable, "-u", str(pasta / SCRIPT), "--work", str(WORK), *os.environ.get("RGR_ARGS", "").split()],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    try:
        for linha in p.stdout:
            if linha.startswith("@@bloco"):
                quadro.update(bloco((WORK / "bloco.txt").read_text()))
            else:
                print(linha, end="", flush=True)
        p.wait()
    finally:
        if p.poll() is None:
            p.terminate()
    if p.returncode:
        aviso("<b>Parou antes do fim.</b><br>Toque em <b>Copiar resultado</b> e cole na conversa com o Claude: "
              "o texto diz onde parou. Tocar no ▶ de novo continua do que já ficou pronto.")
        return
    try:
        from google.colab import files, runtime
        files.download(str(WORK / "resultado.json"))
        print("Desligando a máquina para não gastar suas unidades. O resultado continua aqui em cima.")
        time.sleep(20)  # let the small download finish
        runtime.unassign()
    except Exception:
        pass  # the block above already has what matters


medir()
'''


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("rust_gpu_runtime_t4.ipynb")
    lines = lambda text: text.splitlines(keepends=True)  # noqa: E731
    notebook = {
        "cells": [
            {"cell_type": "markdown", "id": "intro", "metadata": {}, "source": lines(INTRO)},
            {"cell_type": "code", "id": "medir", "execution_count": None, "outputs": [],
             "metadata": {"cellView": "form"}, "source": lines(CELL.rstrip("\n"))},
        ],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": [], "name": "rust_gpu_runtime_t4.ipynb"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
