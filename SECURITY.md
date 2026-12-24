# Security Policy

## Reporting a Vulnerability

Please do **not** open a public GitHub issue for security vulnerabilities, exposed credentials, or exploit proofs-of-concept. Report privately through GitHub Security Advisories (`Security -> Report a vulnerability`) or contact the repository maintainer listed in `pyproject.toml`.

## Supported Versions

| Release Line | Security Status |
|---|---|
| `7.1.1` (Git tag `v7.1.1`, `release-amde-automl`) | Current stable release (protected baseline) |
| `amde/v7.5-foundation` (AIM ULTRA integration branch) | Pre-release / `SOFTWARE_READY / RELEASE_BLOCKED_EXTERNAL` |
| `<= 7.0.x` | Historical / archive only |

## Security Boundaries & Guarantees

- **Zero Pickle Checkpoints:** AIM ULTRA AMF contracts reject `.pt`, `.pth`, `.pkl`, `.pickle`, `.joblib`, `.bin`, and `.ckpt` deserialization; checkpoints require `.safetensors` with SHA-256 and structural validation.
- **No Mandatory External Providers or Secrets:** Core AMDE/AIM ULTRA runs offline with zero tokens, zero outbound network calls, and zero default model downloads.
- **Subprocess & Path Safety:** Isolated execution enforces `shell=False`, scrubbed environments, bounded streams, traversal rejection, Windows reserved-name checks, and symlink rejection.
- **Honest Boundary Disclosure:** In-process holdout guards are **not** OS-level security sandboxes against hostile code executing in the same Python process. `SEPARATE_OS_PROCESS` isolation is not a full VM or syscall jail.
- **CI Least Privilege:** AIM ULTRA and QUAL-003 GitHub Actions workflows run with `permissions: contents: read`.
- **Protected Manifest Integrity:** Root `SHA256SUMS.txt` (`v7.1.1`) remains byte-identical; V7.5 changes are tracked strictly via `manifests/v7.5/V7_5_PROVENANCE_DELTA.json` and `manifests/research/SHA256SUMS_AIM_ULTRA.txt`.
