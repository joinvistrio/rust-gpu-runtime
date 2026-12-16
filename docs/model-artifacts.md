# Model artifacts and oracle provenance

Inspected 2026-12-13. The only shipped demonstration model is the synthetic
`tests/fixtures/oracle_decoder` fixture. No downloaded pretrained checkpoint,
dataset, tokenizer, chat template or training output was identified in this fixture.

`tools/reference_oracle.py` defines the configuration, deterministic sine-generated
weights and a separate NumPy FP64 forward calculation. It writes F32 little-endian
weights in the safetensors layout, then evaluates the exact rounded weights in
FP64. Three oracle cases include nonzero positions. The configuration is
`tiny_decoder`, vocabulary 8, hidden size 8, intermediate size 12, two layers,
two heads, maximum sequence 32. Oracle tolerance: atol 2e-6, rtol 2e-5.

## SHA-256 snapshot

| Artifact | SHA-256 |
| --- | --- |
| tools/reference_oracle.py | `66aeb3842feca614e9a90a8cbc7db95bdca9ae82c95f6a2276afb9bdf2e64585` |
| config.json | `e2fc355296c57e2efb2463203104e7229ba3f525e9a860059b2fdfd0842a9b1c` |
| model.safetensors | `f35acc789c35c9cbc9080c50b74cb807d4600cc143c5114be28f2332cecda828` |
| model.sha256 (sidecar file bytes) | `208319ded2ea3d814513a2d57ae5e1ca76c0c78be5cc5a2602bfc004287f4900` |
| oracle.json | `ecb8ab8ba9d00b7f557cbb383c756fcdd848804dd6035831ac277035734d78fe` |

The sidecar contents match the measured model hash. SHA-256 detects changes
relative to a trusted value; a sidecar supplied by an attacker is not authenticity.
Use the hash of the sidecar file from the audit evidence if checking the sidecar
itself; its value is distinct from the model checksum it contains.

## Regeneration and licensing

The generator requires Python and NumPy as development tools only. It overwrites
the fixture under its own checkout, so regenerate in a disposable copy:

```sh
python tools/reference_oracle.py
sha256sum tools/reference_oracle.py tests/fixtures/oracle_decoder/*
```

Regeneration check, 2026-12-15 (generator SHA-256 unchanged, `66aeb384...4585`):

- Release audit, disposable copy, Python 3.11.2, NumPy 2.4.6, Linux aarch64:
  config.json, model.safetensors, model.sha256 and oracle.json all byte-identical
  to the checkout (oracle max_abs_diff 0).
- Coordinator's earlier run, same Python/NumPy, OpenBLAS 0.3.31.188.0: first three
  files identical; oracle.json identical across all 3 cases, but 7 of 64 FP64
  values differed by 1-2 ULP (max 3.331e-16; reported, not re-run here).

The weights are reproducible on this toolchain. Oracle FP64 values may vary by a
few ULP across runs or BLAS builds, well within atol 2e-6. Other OS, CPU or NumPy
versions are not verified. This is a synthetic fixture, not a trained model.

The project license is GPL-2.0-only, including the project-authored generator
(`tools/reference_oracle.py`) and synthetic fixture materials
(`tests/fixtures/oracle_decoder/*`) where copyright applies. No external weights
license is being inferred from the `.safetensors` extension. Technical provenance
was verified by byte-identical regeneration (2026-12-15), and project authorship
and rights for these synthetic artifacts were confirmed by the project owner
(2026-12-16) for source-only publication under JoinVistrio (`GPL-2.0-only`). No
separate model license or external author attribution is supplied. NumPy retains
its own license and any bundled numerical-library terms; no Python/NumPy binary is
bundled here. Audit those exact versions if distributing the development environment.

The runtime uses a local restricted format reader, not the Apache-2.0 safetensors
crate. Format support does not grant rights to arbitrary third-party weights.
Any future weights/tokenizer/template require origin URL, immutable revision,
license texts, permitted use/redistribution, checksums and approval before bundling.
