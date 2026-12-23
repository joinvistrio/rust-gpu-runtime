# GPU baseline: this runtime against llama.cpp

One notebook, one tap, for a Colab T4:
[open it in Colab](https://colab.research.google.com/github/joinvistrio/rust-gpu-runtime/blob/claude/gpu-colab-baseline/benchmarks/compare/gpu/rust_gpu_runtime_t4.ipynb).
It produces the first comparable GPU numbers and the profile needed to plan our own CUDA
code. **No GPU result has been recorded yet**, and nothing here is a speed claim.

| file | what it is |
| --- | --- |
| `rust_gpu_runtime_t4.ipynb` | the notebook, written by `make_notebook.py`; it only clones this repository and runs the script |
| `colab_bench.py` | builds both engines, measures, profiles, checks accuracy, writes `resultado.json` and `bloco.txt` |
| `gpu_ceiling.py` | time of the model's matrix products alone, through the PyTorch that Colab already has |

## What runs

- **Ours**: the `ggml-cuda-exec` decoder as it ships (`tools/ggml-cuda-exec/build.py`, pinned
  ggml `4b326040f930`), through `crates/backend-nvidia/examples/gpu_bench.rs`. Prefill
  includes creating the KV cache, as `InferenceSession::prefill` does.
- **Ours on llama.cpp's ggml** (`ours-newggml`, optional): the same bridge linked to the ggml
  that llama.cpp built, with its newer kernels and build flags. It separates what the pinned
  ggml costs from what our bridge costs.
- **llama.cpp** `6a72ead8115d` (the commit of the CPU rounds), GPU defaults, NCCL off, every
  layer and the KV cache on the GPU: flash attention on and off, F16 and F32 KV cache, CUDA
  graphs off, and graph optimization on. Its best configuration in each metric is the rival.

Same workload and timing as `../PROTOCOL.md`: model `m` (~122M parameters, F32 weights),
128 prompt tokens in one call, 128 greedy tokens, model loading excluded. Two warm-up runs and
five timed ones per process; six rounds, each in a different order (Williams design), so that
clock and temperature drift falls on everyone. The clocks after each run are recorded.

`llama f32` (F32 KV, no flash attention) is the row with the same arithmetic as ours.
llama.cpp's flash attention does part of its attention in F16 on a T4: it is a fair rival, but not
F32, so both ratios are reported. The ratios are medians of per-round ratios, with their range.
`STATS.md` is the rule for a verdict; this baseline does not apply it.

## Reading the result

- `ms prefill` / `ms decode`: wall time of each phase of our `ggml_cuda_exec_eval`.
- `nós`: share of each op with every graph node run alone and synchronized. Shares only: the
  sum is larger than a real pass.
- `só matmul`: tokens per second if the F32 weight products were the whole model (cuBLAS, one
  synchronize per pass), memory read bandwidth, launch cost and logits download time.
- `precisão`: last-token logits against the FP64 oracle, as a multiple of their deviation.

## Interrupted sessions

Each finished build and each measurement is kept in `/content/rgr`; tapping ▶ again in the same
Colab machine continues from there. The result shown on the page is updated after every round,
so a lost machine still leaves the last partial block to copy. After a complete run the notebook
releases the Colab machine, so it stops using compute units.

## Without a GPU

The flow, the example, the profile and the logits were checked on a CPU, by linking the
unchanged `bridge.c` to a stand-in for `ggml-cuda` that runs ggml's CPU backend. The CUDA
builds, `gpu_ceiling.py` on real PyTorch and the page inside Colab need the first real run.
