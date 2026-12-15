# Optional ggml graph integration into backend-nvidia

Continuation of approved inference Task 6 after the standalone structural path
was independently reviewed. Goal: use the existing validated EmbeddingNormRequest
to construct/inspect the same real upstream graph through Cargo, without compute.

## Implementation

- GPU engineer owns only crates/backend-nvidia source, tests, manifest and build.rs.
- Add an opt-in ggml-structural feature without new registry dependencies.
- Link only explicitly supplied prebuilt native artifacts; build.rs must not
  download, install or silently compile external code. Reuse the reviewed bridge.
- Feature enabled without a native path must still compile and report structural
  executor unavailable. Invalid explicitly supplied paths must fail clearly.
- Use an internal native-availability cfg separate from the requested feature.
- Keep handles/unsafe private and manage ownership with Rust Drop.
- Construct metadata from the existing validated request; table/weights are not
  uploaded and tensor data remains null. Compute is always unavailable.
- Do not change runtime backend selection/capabilities or inference behavior.
- Document explicit native paths, linkage and provenance limits in crate docs.

## Verification

Observe meaningful failing tests before implementation, then test the crate with
default features and all features without native artifacts, followed by a native
configuration using the reviewed coordinator-run1 build. Native tests must inspect
the graph, exercise destruction and preserve unavailable numerical execution.
Run clippy/fmt; coordinator verifies delivery and requests independent review.

## Parallel prerequisite research

OSS Releases owns only docs/cuda-build-prerequisites.md, identifying official
CUDA 12.8.1 Linux aarch64/SBSA packages, SM75 build compatibility, components,
host compiler constraints and terms that must be settled before SDK installation.
No SDK install, EULA acceptance, system change, GPU resource or publication is
part of either task. Source/GPU execution and distribution remain separate gates.
