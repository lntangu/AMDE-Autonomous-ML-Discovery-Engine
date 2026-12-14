# 11 — Security & Threat Model

## 1. Declared Trust Tiers
- **Tier 1 (Curated OSS Containers):** Pinned PyPI/GitHub releases (`AutoGluon`, `FLAML`, `LightAutoML`, `MLJAR`, `FEDOT`, `PyCaret`, `AMDE V7.1`). Isolated via hardened Docker (`--read-only --cap-drop=ALL --security-opt=no-new-privileges --user 10001:10001 --network=none --pids-limit=256`).
- **Tier 2 (JVM / Copyleft Isolated):** `H2O 3.46.0.12` (OpenJDK 17), `TPOT2` (`LGPL-3.0`), `BlueCast` (`GPL-3.0`) run in separate ephemeral containers with zero core linking.
- **Tier 3 (Arbitrary Untrusted Third-Party PR Code):** Standard Docker shares the host Linux kernel and is **insufficient** for hostile arbitrary binaries. **Firecracker or Kata/gVisor microVMs** are mandatory before accepting unvetted external PR submissions.

## 2. Mitigations Implemented & Verified
1. **Secret & Host-Path Isolation:** `scrub_secrets()` (`store.py`) strips tokens (`ghp_`, `sk-`, `AIza`, `AKIA`, `*_TOKEN`, `*_KEY`, `*_SECRET`) and local host paths (`C:\Users\...`, `/home/...`, `/mnt/...`).
2. **Read-Only API & CSP:** `api.py` blocks all non-`GET` methods (`405`), enforces `Content-Security-Policy: default-src 'self'; script-src 'self'; style-src 'self'; object-src 'none'; frame-ancestors 'none'`, `X-Frame-Options: DENY`, and rejects path-traversal IDs (`400`).
3. **XSS & NaN Prevention:** `observatory.js` uses `textContent` DOM construction exclusively (zero `innerHTML`); `sanitize_rfc8259` eliminates `NaN`/`Infinity` poisoning.
4. **Tamper-Evident Logs:** Append-only SQLite event chain (`prev_event_hash -> event_hash`) plus V2.1 `verify_run_bundle()` SHA-256 verification.

## 3. V7.1 Production Website Boundary
The V7.1 branch preview deployment and canonical root Cloudflare Pages URL remain separate identities. No Cloudflare settings, DNS, tokens, or production deployments are modified by this worktree.
