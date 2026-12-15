# Native ggml structural integration

Continuation of Task 6 in the approved inference MVP. This increment exercises
the real C ABI and graph ownership without requiring a CUDA SDK or GPU.

## Scope and ruling

Use ggml commit `4b326040f9303c302abf1ab9703261be2286b167`, previously researched
in `docs/ggml-local-audit.md`. Obtain a local CMake tool in an isolated temporary
environment; do not change global packages. Compile the upstream graph core with
all execution backends disabled. No numerical CPU execution is permitted.

Ruling: the user's renewed continuation authorizes reversible local build-tool
setup and structural integration within Task 6. CUDA SDK installation, acceptance
of NVIDIA terms, external GPU use and redistribution are outside this increment.

## Deliverables

- Implementer owns only `tools/ggml-structural/`; build tools, source archives and
  generated artifacts live under `/var/lib/openbot/tmp/opencode/ggml-structural`.
- Pin and verify upstream source/archive identity; record local CMake package
  version, source, integrity and license evidence. Do not vendor the source tree.
- Provide a private C bridge and Rust harness without new Cargo dependencies.
- Construct a real F32 GET_ROWS -> RMSNorm -> weighted MUL graph with no compute
  backend. Inspect node types, dimensions and dependencies and release ownership.
- Validate dimensions, IDs, lengths, epsilon and checked arithmetic before FFI;
  invalid requests must not reach upstream assertions. Preserve context lifetime
  while graph/tensors are inspected. Numerical compute remains unavailable.
- Provide repeatable commands, structural tests and a clear evidence report.

## Verification

1. Inspect downloaded build configuration and explicitly disable CPU, CUDA,
   other backends, plugin discovery, examples, upstream tests and optional fetch.
2. Compile real upstream native libraries and the bridge/harness. Watch a
   meaningful test fail before completing the corresponding integration.
3. Run structural positive and invalid-input cases. A constructed graph is not
   proof of numerical behavior, CUDA operator support or driver compatibility.
4. Coordinator inspects deliverables and repeats applicable verification.
5. Independent reviewer checks the native boundary, ownership, validation and
   evidence. Record the reviewed snapshot and unresolved limitations.

## Still pending afterward

The CUDA executor, exact SDK/header inventory, CUDA compilation, per-node device
support checks, numerical comparisons, memory/workspace policy, GPU cache,
performance baselines and distribution approval remain separate gates.
