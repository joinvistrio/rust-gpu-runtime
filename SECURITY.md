# Security policy

This is an experimental local CPU reference, with no production security or GPU
execution claim. No training or network serving implementation is included in
the reviewed path. The crate version 0.1.0 is not a security maintenance promise;
no supported release window or response SLA has been established.

## Artifact boundaries

Load only locally trusted, bounded synthetic inputs. The loader validates a
restricted JSON/safetensors schema and checks expected hashes; it is not a sandbox
or a general resource-isolation system. It does not execute Python/model repository
code. A matching hash supplied alongside malicious content does not prove origin.
Keep untrusted files out of privileged contexts and apply process resource limits
when testing malformed artifacts. Do not include secrets in test fixtures or logs.

NVIDIA preflight inspects environment metadata. It does not prove library/driver
compatibility, safe device ownership, asynchronous lifetimes or GPU numerical
correctness. The optional adapter feature currently rejects execution. Do not
interpret mock tests or ignored hardware tests as a safety certification.

## Reporting

A verified private security contact has not yet been established for this
prototype. Do not post secrets or exploitable details in a public issue. Use a
verified maintainer private channel if one is available; establishing and testing
that route is a release prerequisite. No email address or private reporting feature
is promised by this file.

For a non-sensitive report include revision/lock hash, OS/architecture, Rust
version, command, minimal synthetic input and observed error. Redact credentials,
private model content, local usernames and unrelated paths before sharing logs.
Dependency vulnerability scanning and a full security audit remain pending.
