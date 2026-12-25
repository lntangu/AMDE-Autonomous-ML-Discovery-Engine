# AMDE V7.5 Foundation Freeze Report (Phase D + Phase E)

**Date:** `2026-12-25`
**Status:** **`FROZEN_PRIVATE_FOUNDATION`** (tag `v7.5.0-foundation-freeze`, private repo `lntangu/amde-v75-foundation` only; NO public release, NO PyPI, NO merge to protected upstream)
**Frozen Code Commit:** `3c34c55520401c61682384a8c3299a93abc5f2ea`
**Passing 3-OS CI Run:** `51732228488` (`https://github.com/lntangu/amde-v75-foundation/actions/runs/51732228488`) — **`5/5` SUCCESS, `0` Node.js 20 deprecation warnings**
**Machine-Verifiable Manifest:** [`foundation_manifest.json`](../../foundation_manifest.json)

## 1. Severity Reclassification & Hardening Closure (Phase D)

| ID | Finding | Reclassified Severity | Status | Fix & Verification |
|---|---|---|---|---|
| D2.C | DNS rebinding / SSRF TOCTOU & proxy bypass (`sandbox.py`) | **`P1_HIGH`** | `FIXED_AND_TESTED` | Added `_PinnedHTTPSConnection` + `safe_https_fetch()` pinning validated IP with SNI/TLS verification, ignoring ambient proxies, rejecting IPv4-mapped IPv6/CGNAT/RFC2544/mixed-DNS/credentials/bad redirects (`tests/test_phase_d_hardening.py`). |
| D2.B | POSIX post-kill `stdout.read()` hang & unbounded `communicate()` RAM (`sandbox.py`) | **`P1_MEDIUM_HIGH`** | `FIXED_AND_TESTED` | Replaced with non-blocking `selectors` drain capping stored bytes at `max_output_bytes`, `cancel_event`, `SIGTERM`→`SIGKILL` escalation, bounded post-kill drain, and `finally:` FD closure. Verified 512 KiB/128 KiB output, SIGTERM-ignoring child + grandchild, cancellation, FD count hygiene. |
| D2.A | AGKTI manifest `agkti_commit` lag (`96657d3`) | `P2_MEDIUM` | `FIXED_AND_VERIFIED` | AGKTI `ee6462b` auto-resolves clean `git rev-parse HEAD` + `agkti_source_dirty`; re-exported `agkti-eng-pkg/1.1.0` (`05c6ba992f09c2d6989cefe3f68eb946af195ac1ad5c8969b2f1c1db55ba2a88`, `agkti_source_dirty: false`) at `fed02a4`. Validated & probed `9/9 PASS` on V7.5 `3c34c55`. |
| D2.D | Native module cache keyed by `id(mod)` (`compute.py`) | `P2_LOW_MEDIUM` | `FIXED_AND_TESTED` | Switched to `weakref.WeakKeyDictionary` + `reset_native_core_cache()`. |
| D2.E | Loose CI Python dep ranges & Node 20 Actions warnings | `P2_MEDIUM` | `FIXED_AND_VERIFIED` | Added `requirements-ci.txt` & `requirements-classic-ci.txt` (py3.10 vs >=3.11 markers); SHA-pinned `actions/checkout@v7.0.1`, `actions/setup-python@v7.1.0`, `actions/upload-artifact@v7.0.2`. `0` deprecation warnings. |
| D2.F | Pure-Python wheel size diff across OSes | `P3_INFO_LOW` | `VERIFIED_AND_IMPROVED` | Root-caused to zip timestamps + Windows `METADATA` `\r\n` (+10 B). Added `SOURCE_DATE_EPOCH`: all 4 POSIX pure-Python wheels now **bit-identical** (`a8f39cf7...`), all 3 Linux native wheels **bit-identical** (`dcb28e6d...`), and all 5 builds share `PY_PAYLOAD_SHA256 = c2e6a390...`. |

Also updated stale docstring in `src/amde_v75/knowledge.py:18` (`agkti-eng-pkg/1.x`).

## 2. Freeze Governance Rules

- Do **not** modify `<V75_BASELINE_ROOT>` for V8 feature work; V8 develops strictly in `<UNIFIED_REPO_ROOT>`.
- Only P0/P1 defects or security vulnerabilities may open a patch against the frozen V7.5 baseline, with full regression & 3-OS CI evidence.
- Protected upstream (`05cda258`), `aim-ultra-ga-20261224` (`8122a33`), `release-amde-automl`, `v6.0.0`, `v7.1.1`, and AGKTI (`fed02a4`) remain untouched.
