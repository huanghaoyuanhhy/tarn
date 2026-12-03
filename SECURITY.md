# Security Policy

## Supported Versions

Tarn is in early development (`0.1.x`). Security fixes are applied to the
latest commit on `main` and the current `0.1.x` release line:

| Version | Supported |
| ------- | --------- |
| `0.1.x` | Yes       |

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues or
pull requests.**

Report vulnerabilities privately through GitHub Security Advisories:

- <https://github.com/huanghaoyuanhhy/tarn/security/advisories/new>

When reporting, please include:

- A clear description of the vulnerability and its potential impact.
- The affected version or commit hash.
- Minimal reproduction steps or a proof of concept.
- Any suggested mitigations or fixes, if known.

### Response Expectations

This project is maintained on a best-effort basis:

- **Acknowledgment:** within 3 business days.
- **Initial triage and status update:** within 7 days.
- **Disclosure:** we aim to coordinate disclosure once a fix or mitigation is
  ready and will credit reporters who wish to be acknowledged.

## Security Scope and Trust Model

Understanding Tarn's deployment assumptions is essential when evaluating or
operating the service:

### HTTP API Trust Boundary

Tarn's HTTP server does **not** currently implement authentication,
authorization, or TLS. It binds to `127.0.0.1:8080` by default and is intended
only for loopback use or deployment behind an authenticated TLS reverse proxy
on a trusted private network. Do not expose the HTTP listener directly to
untrusted networks or the public internet.

### Object-Storage Credentials and Sources

Control-plane endpoints (such as `PUT /v1/sources/{name}`) accept
object-storage credentials in JSON request bodies and configure S3 endpoints
(`static` or host `iam` credentials) as well as local filesystem (`fs`) roots.
Any caller that can reach Tarn's HTTP API must be treated as a trusted
operator, because source registration can trigger outbound requests to
configured S3 endpoints, use the host's IAM credentials when `cred.type = "iam"`
is requested, or access host paths configured under an `fs` source.

### AES-256-GCM Catalog Vault

Tarn can seal catalog snapshots (including stored source credentials) at rest
using an AES-256-GCM envelope bound to the snapshot's object key via `[vault]`
(`provider = "static"`). When `[vault]` is omitted or set to `noop`, catalog
snapshots are stored as plaintext JSON. Configure the encrypted vault whenever
storing source credentials in shared or remote object storage, and protect the
vault key material accordingly.

### In-Scope Vulnerability Classes

Reports are welcome for issues affecting:

- Cryptographic or envelope-authentication flaws in the AES-256-GCM catalog
  vault (`tarn-core::vault`).
- Unintended leakage or exposure of storage credentials or vault keys in logs,
  diagnostics, or serialized state.
- Path traversal or tenant/source boundary escapes in storage, catalog, or
  Iceberg location resolution.
- Memory safety bugs, panics, or resource exhaustion when parsing untrusted
  Iceberg metadata, Parquet data files, or TIDX index artifacts. (Tarn enforces
  `unsafe_code = "forbid"` across workspace crates, though transitive
  dependencies such as storage, compression, and cryptography crates include
  `unsafe` or native code.)
