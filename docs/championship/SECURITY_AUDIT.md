# AMDE Championship Arena — Security & Isolation Audit

**Protocol:** `1.0.0`  
**Audit Date:** `2026-12-08`  
**Official Evidence:** [`results/arena/official/container_security_audit_v2_1.json`](../../results/arena/official/container_security_audit_v2_1.json), [`results/arena/official/container_security_audit_v2.json`](../../results/arena/official/container_security_audit_v2.json), [`results/arena/official/container_security_audit.json`](../../results/arena/official/container_security_audit.json), [`.github/workflows/arena-official-qualification.yml`](../../.github/workflows/arena-official-qualification.yml), [`docker/arena/Dockerfile.official`](../../docker/arena/Dockerfile.official)

## 1. Threat Model & Security Boundary

Untrusted competitor code must never:
1. Access GitHub tokens (`GITHUB_TOKEN`) or deployment/API secrets (`OPENAI_API_KEY`, `FIREBASE_TOKEN`, `CLOUDFLARE_API_TOKEN`).
2. Reach host networks or external endpoints during evaluation (`--network=none`).
3. Modify read-only benchmark datasets, staged SHA-256 manifests, or evaluator harnesses (`-v workspace:/workspace:ro`, `-v staged:/staged:ro`, `--read-only`).
4. Run as UID 0 (`root`), retain Linux capabilities, or escalate privileges (`--user 10001:10001 --cap-drop=ALL --security-opt=no-new-privileges`).
5. Trigger on external pull requests with elevated permissions (official qualification runs **only** on `push` to `research/amde-championship-arena` or `workflow_dispatch`, with `permissions: contents: read`).

## 2. Live Container Security Self-Test Verification (V1 `48036091355`, V2 `48052375157`, V2.1 `48059725331`)

Executed `amde-arena security-self-test --json` **inside** the live hardened Docker container on `ubuntu-22.04` prior to any qualification shard:

| Check | Invariant Tested | Result | Verified Runtime Evidence |
|---|---|---|---|
| `non_root_user` | `uid != 0 and gid != 0` | **PASS** | `uid=10001, gid=10001, user=arena` |
| `read_only_rootfs` | Write to `/amde_ro_probe_should_fail` blocked | **PASS** | `[Errno 30] Read-only file system` |
| `capabilities_dropped` | `CapEff == 0` in `/proc/self/status` | **PASS** | `cap_eff=0000000000000000` |
| `no_new_privs` | `NoNewPrivs == 1` in `/proc/self/status` | **PASS** | `value=1` |
| `network_disabled` | TCP socket egress `1.1.1.1:443` fails | **PASS** | `[Errno 101] Network is unreachable` |

- Overall self-test verdict: **`all_passed: true` (`5/5` invariants verified)**.
- Container resource caps enforced across qualification jobs: `--cpus=2.0`, `--memory=4g`, `--memory-swap=4g`, `--pids-limit=256`, `--tmpfs /tmp:rw,noexec,nosuid,size=1024m,mode=1777`.

## 3. Residual Assumptions & Host vs CI Distinction

- **Host environment (`WSL/Windows` dev machine):** `docker` daemon is inactive locally and host internet access is active, so running `amde-arena security-self-test --json` on the developer host intentionally returns `all_passed: false` (`network_disabled: false`, `no_new_privs: false`) and host runs remain strictly classified as `SMOKE_NON_OFFICIAL` / `UNSANDBOXED_LOCAL_NON_OFFICIAL`.
- **Docker vs MicroVM (Firecracker/Kata):** Linux kernel namespaces + seccomp + `cap-drop=ALL` + `--read-only` + `--network=none` strongly isolate open-source benchmark packages audited in `Dockerfile.official`; for arbitrary malicious untrusted third-party binaries from unknown PR authors, a dedicated Firecracker/gVisor VM boundary remains recommended before opening automated external PR submissions.
- **Workflow Secret Hygiene:** `arena-validation.yml`, `arena-results-validation.yml`, `arena-leaderboard.yml`, and `arena-official-qualification.yml` all lock top-level `permissions: contents: read`; `subprocess_runner.scrub_environment()` strips secret environment variables (`*_TOKEN`, `*_API_KEY`, `*_SECRET`, `*_KEY`).
