# Support matrix

This matrix describes the scope and evidence for the MVP. The presence of a
planned target is not a support claim. “Supported” applies only to the exact
scope in its row, not to unlisted hardware or inference capabilities.

## Status meanings

- **Planned** — intended work; implementation and validation may not exist.
- **Tested** — the exact item was exercised by a recorded test or smoke run.
- **Supported** — the exact documented scope has an implementation and a
  repeatable validation path.

| Scope | Planned | Tested | Supported | Notes |
| --- | --- | --- | --- | --- |
| Rust workspace and core-crate metadata | Complete | Yes — metadata integration tests | Yes — workspace structure only | Does not imply inference support. |
| CPU inference runtime | Yes | No | No | CPU-first implementation is the initial development direction. |
| NVIDIA T4 inference smoke test | Yes — first GPU smoke target | No | No | Target for a future, explicitly recorded smoke run. |
| Other NVIDIA GPUs | Not yet committed | No | No | No universal NVIDIA support is claimed. |

GPU backend work is optional and future-facing. The current foundation does not
install CUDA, require a GPU, or rely on Colab.
