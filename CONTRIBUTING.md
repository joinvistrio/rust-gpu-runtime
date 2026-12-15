# Contributing

Keep changes small and tied to an existing inference task. Project contributions
are GPL-2.0-only; submit only material you have the right to license. Preserve
third-party notices and identify copied/adapted code and its exact origin. Do not
add Apache-2.0-only dependencies to this GPL-2.0-only graph without resolving the
project license decision first. Do not change the project license by implication.

## Local checks

Use the root workspace and Cargo.lock. Rust stable was checked as 1.100.1 on Linux
aarch64; no minimum supported Rust version or universal platform promise is set.

```sh
cargo fmt --all -- --check
cargo test --locked --workspace --all-targets --all-features
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo run --locked -p runtime-cli -- --model tests/fixtures/oracle_decoder --tokens 1,3 --generate 2
```

Add `--offline` to Cargo commands only after dependencies are cached. Use an
isolated CARGO_TARGET_DIR for concurrent checks. Do not regenerate fixture files
without reviewing their hashes and independent oracle results.

## Evidence expected in a change

- State the exact revision, command, environment, test count, skips and failures.
- For defects, reproduce first, add meaningful regression coverage, then verify.
- Keep CPU-reference correctness separate from GPU execution and speed results.
- Preserve explicit rejection of unsupported backends; no silent CPU fallback.
- Keep GPU tests separate and run only on an approved recorded runner. Ignored
  hardware tests stay pending without such a run.
- Benchmark submissions need raw samples, model/config hashes, loading/warmup
  exclusions, synchronization, source/binary identity and a matched baseline for
  comparisons. Prefix recomputation is not KV caching.
- New crates need exact versions, resolved features, license text/notice review
  and a documented redistribution decision. CUDA bindings and SDK terms are separate.
- Never add downloaded weights, tokenizers, datasets or CUDA binaries without
  provenance and redistribution permission.

The [release checklist](docs/release-checklist.md) records pending gates. Training,
distributed execution, optimized kernels and a production service are future work.
Independent review is required; passing local checks does not authorize publication.
