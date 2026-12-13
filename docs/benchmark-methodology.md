# Benchmark methodology

No inference benchmark is defined by the workspace foundation alone. When a
benchmark is added, every result must include the following fields so that it
can be interpreted and reproduced.

## Required report fields

- **Hardware:** CPU model and core count, memory capacity and type, and (for a
  GPU run) exact accelerator model and memory. Record relevant power limits if
  available.
- **Baseline:** identify the implementation and revision used as the comparison
  baseline, its configuration, and the reason it is an appropriate comparator.
  Include baseline measurements alongside candidate measurements.
- **Software environment:** operating system and kernel, Rust toolchain, runtime
  revision, and (for GPU runs) driver and backend versions.
- **Workload:** model and revision, input shape and sequence lengths, batch size,
  precision, and any decoding or inference parameters.
- **Procedure:** warm-up count, measured iteration count, repetitions, timing
  method, synchronization policy, and whether compilation or data transfer is
  included.
- **Results:** report the metric and units (for example latency or throughput),
  aggregation method, and variability across repetitions.

Compare candidate and baseline under the same hardware, workload, software
conditions, and measurement procedure. State deviations rather than silently
mixing results. Keep CPU runs available as the initial development path; GPU
benchmarks are optional and must not assume Colab. The NVIDIA T4 is the first
planned GPU smoke target, not evidence of support for other NVIDIA devices.
