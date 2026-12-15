# 11 — Security & Threat Model

## 1. Declared Trust Tiers & Container Fleet Status (`docker/gc2/`)
- **Tier 1 (Curated OSS Containers):** Pinned PyPI/GitHub releases (`AutoGluon 1.6.3`, `FLAML 2.8.0`, `LightAutoML 0.4.2`, `MLJAR 1.4.1`, `FEDOT 0.7.5`, `PyCaret Core 3.5.0`, `AMDE V7.1.0`) plus Track B `TabICL 2.2.1` (`HF_HUB_OFFLINE=1`).
- **Tier 2 (JVM / Copyleft Isolated):** `H2O 3.46.0.12` (`OpenJDK 17`), `TPOT2 1.1.0` (`LGPL-3.0`), `BlueCast 1.6.4` (`GPL-3.0`) isolate runtime execution without linking into AMDE core.
- **Hardened Container Spec (`11` Dockerfiles in `docker/gc2/`):**
  - Pinned `python:3.11-slim-bookworm` / `3.12-slim-bookworm` bases, non-root `USER 10001:10001`, unified thread env caps (`OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=4`, `MKL_NUM_THREADS=4`), zero embedded credentials.
  - Frozen runtime flags (`FROZEN_TIER_RESOURCE_POLICY`): `--network=none --read-only --tmpfs /tmp:rw,noexec,nosuid,size=<1g|2g> --cap-drop=ALL --security-opt=no-new-privileges --pids-limit=256 --cpus=4 --memory=<4g|8g> --memory-swap=<4g|8g>` (swap disabled; `4g` for `small`, `8g` for `medium`/`large`), plus minimal whitelisted `/opt/amde` runtime payload (zero `.git`, secrets, docs, tests, or `runner.py`).
  - Holdout contract inside container: `y_test` is never staged into `/input` and is strictly evaluator-only; unlabeled `X_test` is staged read-only for post-fit prediction (Tier-1/2 adapters verified not to read `X_test` during `.fit()`, while Tier-3 untrusted code requires microVM + two-container fit/predict split).
- **Host Daemon Qualification Status (`docker/gc2/image_manifest.json`):** `BLOCKED_DOCKER_DAEMON_UNAVAILABLE` (`runtime_isolation_tier: UNQUALIFIED_NO_LINUX_DOCKER_ENGINE`). On this Windows host, `com.docker.service` is stopped and requires Administrator elevation, and `runsc` is absent. Preflight (`src/amde/arena/gc2/runner.py`) enforces **fail-closed** blocking of `OFFICIAL_SANDBOXED` until containers are built and verified on a Linux Docker host.
- **Tier 3 (Arbitrary Untrusted Third-Party Code):** Standard Linux containers share the host kernel and are **insufficient** for hostile arbitrary code. **gVisor (`runsc`) or Firecracker/Kata microVMs** are mandatory before executing unvetted third-party PR code.

## 2. Mitigations Implemented & Verified
1. **Secret & Host-Path Isolation:** `scrub_secrets()` (`store.py`) strips tokens (`ghp_`, `sk-`, `AIza`, `AKIA`, `*_TOKEN`, `*_KEY`, `*_SECRET`) and local host paths (`C:\Users\...`, `/home/...`, `/mnt/...`). All staged datasets sit outside Git under `GC2_STAGING_DIR`.
2. **Official-Only Default Read-Only API & CSP (`api.py`):** Defaults to `include_demo=False` (`serve-observatory` requires `--include-demo` opt-in for dev data), blocks mutations (`405`), enforces strict `Content-Security-Policy`, `X-Frame-Options: DENY`, `Cache-Control`, and rejects path traversal (`400`/`404`).
3. **XSS & NaN Prevention:** `observatory.js` builds DOM via `textContent` cleanly (zero `innerHTML`); `sanitize_rfc8259` eliminates `NaN`/`Infinity`.
4. **Tamper-Evident Provenance:** Append-only SQLite WAL event hash chain (`prev_event_hash -> event_hash`) with SQL metadata column parity checks + `verify_run_bundle()` SHA-256 verification + `SHA256SUMS.txt` completeness check.

## 3. V7.1 Production Website Boundary
The V7.1 branch preview deployment and canonical root Cloudflare Pages URL remain separate identities. Zero Cloudflare settings, DNS records, tokens, or production deployments are modified by this research branch.
