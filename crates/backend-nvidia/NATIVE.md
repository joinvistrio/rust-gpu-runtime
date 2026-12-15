# Optional structural ggml graph

`ggml-structural` exposes metadata-only graph construction through the bridge in
`tools/ggml-structural/bridge.c` for three structural graphs: the 3-node
embedding+RMSNorm slice (`StructuralGraph`), the full dense decoder-only forward
graph without KV cache (`DecoderStructuralGraph`), and the KV-cached dense
decoder forward graph (`DecoderKvStructuralGraph`: per-layer `[hidden, max_seq]`
F32 KV cache buffers, `VIEW` + `CPY` cache write slices expanded topologically
before attention reads, `VIEW` `[head_dim, num_heads, past_len + count]` reads,
causal `[past_len + count, count]` masked `SOFT_MAX`, `MUL_MAT` with explicit
`GGML_PREC_F32` accumulator and `src[1]` policy, RoPE NORMAL, SwiGLU, residual
`ADD`, final RMSNorm and `lm_head`). It does not execute numerical operations,
upload weights or integrate a CUDA decoder into inference selection.

Without `GGML_STRUCTURAL_DIR`, even `--all-features` compiles without native
linkage. `StructuralGraph::available()`, `DecoderStructuralGraph::available()`,
and `DecoderKvStructuralGraph::available()` are false and construction returns
`ExecutorUnavailable`. This is separate from the always-unavailable compute API.

On Linux, enable the feature and supply an absolute directory containing
`libstructural.so` and `build/src/libggml-base.so`, prepared using the structural
tool's documented source verification and build steps:

```sh
GGML_STRUCTURAL_DIR=/var/lib/openbot/tmp/opencode/ggml-structural/coordinator-run3 cargo test --offline --locked -p backend-nvidia --features ggml-structural --test structural_graph --test decoder_structural_graph --test decoder_kv_structural_graph
```

The build script checks file presence and links the crate's own executable/test
targets with absolute runtime search paths. Cargo does **not** propagate these
`rustc-link-arg` paths to executables in a consuming package. Consumers must
configure their own loader paths or executable rpath. For example, after building
the consumer with the feature and `GGML_STRUCTURAL_DIR`, run its executable with:

```sh
LD_LIBRARY_PATH="$GGML_STRUCTURAL_DIR:$GGML_STRUCTURAL_DIR/build/src" /absolute/path/to/consumer
```

The variable must be defined in the calling shell before this command. Merely
setting it for a prior Cargo build does not retain it in subsequent commands.
Both the bridge and its ggml-base dependency must be discoverable. Without loader
configuration, a consumer can compile but fail at startup with exit 127.
The standalone downstream check builds and executes a real external consumer:

```sh
python3 tools/ggml-structural/check_downstream.py --native /var/lib/openbot/tmp/opencode/ggml-structural/coordinator-run3 --output /var/lib/openbot/tmp/opencode/ggml-downstream-fresh
```

The build script never downloads, compiles or installs external code. The directory is
a trusted executable input, not an attested artifact: the caller must verify the
source, bridge and library bytes before use. File presence, successful linking
and graph inspection are not proof of provenance or a sandbox. Linux loader
environment overrides and transitive search paths still apply. The prepared
bridge has its own ggml-base runtime search path. Keep these artifacts available
and unchanged while running the resulting executable; do not redistribute it
as a portable release. A changed file triggers Cargo's build script, but is not
automatically audited. An invalid explicit directory fails the build.

`EmbeddingNormRequest::structural_graph()`, `DecoderGraphRequest::structural_graph()`,
and `DecoderKvGraphRequest::structural_graph()` read only validated IDs, positions
and shape metadata during construction. The native owners retain no borrowed inputs.
The opaque graphs are neither Clone, Send nor Sync and release their contexts in
Drop. Table and weight contents are not copied or checked for finitude here.
Native allocation/assert failures can still abort; repeated destruction is not
general leak detection.

## Optional `ggml-cuda-exec` numerical decoder bridge

`ggml-cuda-exec` links the separate CUDA-only (`GGML_CPU=OFF`, `GGML_BACKEND_DL=OFF`)
native bridge built from `tools/ggml-cuda-exec/bridge.c` (`libggml_cuda_exec.so`)
against the pinned upstream `ggml` commit (`4b326040f9303c302abf1ab9703261be2286b167`).
Without `GGML_CUDA_EXEC_DIR`, even `--all-features` compiles without CUDA linkage,
`CudaDecoderExecutor::available()` is false, and executor creation returns
`CudaDecoderError::ExecutorUnavailable`.

On a Linux host with NVIDIA GPU and CUDA toolkit, build `libggml_cuda_exec.so` via
`tools/ggml-cuda-exec/build.py` and pass the absolute output directory through
`GGML_CUDA_EXEC_DIR`:

```sh
GGML_CUDA_EXEC_DIR=/tmp/ggml-t4/cuda-exec-fast \
  cargo test --locked -p backend-nvidia --features ggml-cuda-exec --test cuda_decoder_gpu -- --ignored --nocapture
```

As with `ggml-structural`, Cargo does **not** propagate `rustc-link-arg` rpaths to
external consuming executables. Consumers must set their own rpath or supply all three
native directories in `LD_LIBRARY_PATH`:

```sh
LD_LIBRARY_PATH="$GGML_CUDA_EXEC_DIR:$GGML_CUDA_EXEC_DIR/build/src:$GGML_CUDA_EXEC_DIR/build/src/ggml-cuda${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  /absolute/path/to/consumer
```

Run `python3 tools/ggml-cuda-exec/check_downstream.py --native "$GGML_CUDA_EXEC_DIR" --output /tmp/ggml-cuda-downstream`
to verify external consumer build, exit 127 without `LD_LIBRARY_PATH`, and real CUDA
device discovery with the three documented directories. Runtime selection integration
(`runtime-backend` / `runtime-inference` / `runtime-cli`), GPU benchmarking, and
distribution approval remain separate steps.
