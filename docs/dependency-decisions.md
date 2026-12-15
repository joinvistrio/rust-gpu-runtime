# Dependency decisions

## GPL-2.0-only and tensor file interoperability

The project code is GPL-2.0-only as requested by its owner. The upstream
`safetensors` Rust crates 0.8.0 and 0.3.3 declare Apache-2.0 in their published
package metadata. Apache-2.0-only code is not compatible with distributing a
combined GPL-2.0-only work. Do not add this crate to the dependency graph.

This does not prevent reading files using the safetensors file format. Implement
a narrow, independent F32 reader based on the public format specification, without
copying upstream implementation. Validate header length, duplicate keys, shapes,
byte count, offsets, overlap, gaps, trailing payload and all checked arithmetic.
F32 tensors are little endian. Reject unsupported dtypes explicitly.

JSON parsing may use the MIT license option of serde and serde_json. SHA-256 may
use the MIT option of sha2. Audit the resolved transitive graph before distribution.
Use the independent NumPy oracle through a separate file-based development tool;
it is not linked into the Rust executable.

The file format specification is available at:
https://github.com/huggingface/safetensors#format

Metadata checked locally with `cargo info safetensors@0.8.0`,
`cargo info safetensors@0.3.3`, `cargo info serde_json@1.0.157`,
and `cargo info sha2@0.10.9` on 2026-12-13.

## GPU and training dependencies

Candle, Burn, CUDA bindings and other proposed libraries remain candidates,
not approved dependencies. Their exact versions, license choices, transitive
dependencies and redistribution requirements must be checked before linking.
CPU correctness work can proceed independently of those choices.
