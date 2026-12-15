# Inference measurements

Run from the repository root:

```sh
cargo run --offline --release -p runtime-bench -- --backend cpu --fixture tiny_decoder --warmup 2 --repetitions 5
```

The `tiny_decoder` alias selects `tests/fixtures/oracle_decoder`, the synthetic
model checked against the independent NumPy oracle. Use `--model DIR` and
`--tokens 1,3` for another validated model and prompt. Output is one JSON
manifest; failures use stderr and exit 2. NVIDIA requests fail explicitly.

Each iteration resets the same prompt, times prefill, then times one greedy
decode. Warmup iterations, model loading, hashing and JSON output are excluded.
The CPU executes synchronously. Prefill builds a per-layer FP64 key/value cache;
decode evaluates only the new token against cached attention keys and values.
FP64 K/V payload uses 16 × layers × tokens × hidden-size bytes, plus allocation
overhead and temporary tensors. Context limits do not impose a global RAM budget;
transactional error handling does not cover allocation failure or process abort.
Raw nanosecond samples and nearest-rank
p50/p95/p99 are retained. Five samples are only a smoke test, insufficient for
reliable tail latency conclusions. OS scheduling and other processes affect it.

The schema v2 manifest records hardware, kernel, compiler observed at runtime,
build profile, config and weight hashes, batch, prompt, warmup and repetitions.
`observed_source_revision` and `observed_source_sha256` describe the Git tree
found at runtime, using paths from the repository root regardless of the current
subdirectory. They do not identify the source used to compile the executable.
`executable_sha256` hashes the executable running the measurement;
`build_source_sha256` is null because build-source provenance is unavailable.
Archive the executable and source snapshot separately. A stale binary can observe
newer source files; the report makes no assertion that they correspond. The
compiler found at runtime may also differ from the compiler used for that binary.
Source/artifact changes detected between the before/after checks reject the report;
these checks are not a defense against adversarial concurrent file replacement.

`validate()` checks report structure, checksums and sample consistency. It does
not certify external reports, the stated procedure or the truth of free-text
hardware, baseline, dtype and synchronization descriptions.

`baseline` explicitly states no comparison was performed. This is a CPU smoke
measurement, with F32 weights/output and F64 intermediates. It provides no
competitive performance evidence. Memory usage, memory type and queue latency
are unmeasured; null values do not mean zero. There is no serving queue here.
No CUDA, GPU or training performance is measured.

Matched external baselines and GPU measurements remain pending. Follow
`docs/benchmark-methodology.md` before claiming performance improvements.
