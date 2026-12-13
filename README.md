# Rust GPU Inference MVP

A CPU-first foundation for a Rust inference runtime. This initial workspace
establishes project metadata and support policy; it does not yet implement
model loading, inference, or a GPU backend.

## Development

Run the workspace checks with:

```sh
cargo test
```

The first GPU smoke-test target, once a backend exists, is an NVIDIA T4. This is
a deliberately narrow validation target, not a claim of support for all NVIDIA
GPUs. See the [support matrix](docs/support-matrix.md) for the current status
and [benchmark methodology](docs/benchmark-methodology.md) for required
benchmark records.

The project is licensed under GPL-2.0-only; see [LICENSE](LICENSE).
