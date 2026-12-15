# ggml structural C ABI experiment

Verified locally 2026-12-14 on Linux aarch64, GCC 12.2.0, rustc 1.100.1.
This standalone tool builds real upstream ggml metadata through a private C
bridge owned by Rust RAII. It does not integrate into the runtime or Cargo.
No backend, GPU, tensor payload upload or numerical operator is executed.

The bridge exposes three metadata-only structural graphs:

1. Three-node embedding slice (`structural_*`): `GET_ROWS(F32 table, I32 IDs) -> RMS_NORM -> MUL(F32 weight)`.
2. Full dense decoder forward graph without KV cache (`decoder_structural_*`):
   `GET_ROWS -> N * (weighted RMS_NORM, Q/K/V MUL_MAT, RESHAPE, ROPE NORMAL, PERMUTE, QK MUL_MAT, causal SOFT_MAX with 1/sqrt(head_dim) and max_bias=0, V PERMUTE + CONT, PV MUL_MAT, PERMUTE + CONT_2D, O MUL_MAT, residual ADD, weighted FFN RMS_NORM, gate/up MUL_MAT, UNARY SILU, MUL, down MUL_MAT, residual ADD) -> final weighted RMS_NORM -> lm_head MUL_MAT`. Every `MUL_MAT` sets and verifies `GGML_PREC_F32` on accumulator and `src[1]`. Exact graph node count is `4 + 29 * num_layers` (`62` for the 2-layer `oracle_decoder` dimensions).
3. KV-cached dense decoder forward graph (`decoder_kv_structural_*`): extends the full decoder with per-layer `[hidden, max_seq]` F32 `k_cache`/`v_cache` leaves, `VIEW` + `CPY` writes at byte offset `past_len * nb[1]` expanded into the `ggml_cgraph` topologically before attention reads, `VIEW` `[head_dim, num_heads, past_len + count]` reads, and `[past_len + count, count]` causal `SOFT_MAX` masking. Supports prefill (`past_len = 0`), single-token incremental decode (`past_len > 0, count = 1`), and chunked continuation (`past_len + count <= max_seq`). Exact graph node count is `4 + 34 * num_layers` (`72` for the 2-layer `oracle_decoder` dimensions). Inspection verifies write-before-read graph node order for every layer (`index(k_cpy) < index(kq)` and `index(v_cpy) < index(v_cont) < index(kqv)`).

Rust validates positive I32 dimensions, checked byte counts, repeated/in-range
IDs, consecutive in-range positions, and finite positive f64 epsilon/rope_theta
that remain finite positive as F32 before FFI. The C bridge repeats validation
before ggml constructors/asserts. The ABI is private and requires valid
pointer/count pairs from Rust; it is not a public untrusted-pointer API. The
metadata-only arena uses no_alloc=true. Every tensor data pointer is checked
null. No input/output tensor payload is allocated.

Inspection verifies table [8,3], IDs [3], weight [8], intermediate/output [8,3],
F32/I32 types, contiguous layout, RMS epsilon, node order and every expected
source edge. The inputs are IDs [2,0,2]. There are exactly three numerical graph
nodes. Rust Drop frees the native context and bridge owner; the test repeats
this 32 times. This exercises destruction without proving absence of all leaks
or validating any numerical output. compute() always returns Unavailable.

## Reproduce

Run from the runtime project root on this aarch64 host:

```sh
python3 tools/ggml-structural/prepare.py
python3 tools/ggml-structural/build.py --source /var/lib/openbot/tmp/opencode/ggml-structural/ggml-4b326040f9303c302abf1ab9703261be2286b167 --output /var/lib/openbot/tmp/opencode/ggml-structural/fresh-run --cmake /var/lib/openbot/tmp/opencode/ggml-structural/venv/bin/cmake
```

Use a fresh output directory. prepare.py downloads over HTTPS, verifies the
archive hash, rejects archive links/unsafe paths and verifies previously extracted
files byte-for-byte. The pinned CMake wheel hash is checked against PyPI HTTPS
metadata and recorded in preparation.json. The script is intentionally aarch64;
it does not silently substitute another wheel. No global/sudo install occurs.
build.py has no network commands and explicitly disables CPU/CUDA/all other
backends, dynamic plugins, examples, tests, OpenMP/fetch and optional download
paths. It verifies the disabled settings in CMakeCache. CMake reports
FETCHCONTENT_FULLY_DISCONNECTED unused because these disabled paths never invoke
FetchContent. This flag alone is not an egress sandbox or proof that arbitrary
upstream CMake cannot use the network. No SDK or NVIDIA terms were installed.

## Source and license evidence

- ggml revision: 4b326040f9303c302abf1ab9703261be2286b167, base version 1.2.0.
- Source: https://codeload.github.com/ggml-org/ggml/tar.gz/4b326040f9303c302abf1ab9703261be2286b167
- Archive SHA256: 551c1f83c226d1ccd13f9be851f509791a98e81ad9b6f24ff262289dbaa7cdbd.
- ggml LICENSE: MIT, SHA256 94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d.
- CMake wheel 3.31.10: cmake-3.31.10-py3-none-manylinux_2_17_aarch64.manylinux2014_aarch64.whl.
- Wheel SHA256: a4a5615f31f692c9b9aa8b365704e4b76172348af6fa40e16fea3f118bb01194.
- Wheel URL and hash recorded outside the repo in preparation.json.
- Wheel contains LICENSE_BSD_3 (SHA256 a39f63ec8a8e9d63ee8fd85eac9eda615995216eff43c500f68c08d4c922bf3f)
  and LICENSE_Apache_20 (SHA256 73ba74dfaa520b49a401b5d21459a8523a146f3b7518a833eea5efa85130bf68).
  Bundled CMake Copyright.txt is BSD-style, SHA256 0676e30827684487aa0ea8f72f01e9460a6320fa34a2888df0ad1dd3e8a06eb8;
  bundled KWSys and zlib notices also exist. This is a separate build tool,
  not an Apache-only linked runtime dependency. No full wheel binary audit or
  redistribution approval is implied.

New bridge, harness and scripts declare GPL-2.0-only. No tarball or third-party
source is vendored in the project. CMake reports commit unknown because source
comes from the hash-verified archive without .git metadata.

## Verification and limits

RED: rustc --test harness.rs failed linking missing structural_create/inspect/destroy
before bridge implementation. GREEN: run2.log records successful ggml-base and
ggml shared builds, C bridge with -Wall -Wextra -Werror, Rust harness with
-D warnings, and three passing tests: Rust validation, native defense checks,
and upstream graph structure/destruction. Artifacts/logs live only under
/var/lib/openbot/tmp/opencode/ggml-structural/run2 and run2.log.
readelf NEEDED entries show bridge -> ggml-base/libc; ggml/ggml-base depend on
the C/C++ system runtime, with no CPU/CUDA backend library dependency.

This proves a structural C ABI path on this host. ggml-base still contains host
utilities and quantization code; excluding backends does not mean its sources
contain no numerical functions. The harness calls none of those compute paths.
OOM/assert/abort upstream behavior is not generally converted into Rust Result.
Memory sanitizer/leak checking, CUDA build, GPU operator support, numerical
correctness, performance, full decoder execution and redistribution are PENDING.
Existing runtime sources/manifests/lock/docs are untouched. Native CUDA build
and runtime integration require a separately authorized next increment.
