# FK-V75-DNS-REBIND — Pre-connection DNS check alone was vulnerable to DNS rebinding / TOCTOU SSRF

- **Category:** `security-findings`
- **Evidence Class:** `REAL_DEFECT`
- **Lifecycle State:** `REGRESSION_VERIFIED`
- **Root-Cause Confidence:** `VERIFIED`
- **Affected Component / Version:** `src/amde_v75/sandbox.py` / `pre-3c34c55 (V7.5 Phase D hardening)`
- **First Known Commit / Run:** `b20b3ea (fixed in 3c34c55520401c61682384a8c3299a93abc5f2ea)`
- **Environment:** Python HTTPS client across POSIX/Windows
- **Last Reviewed:** `2026-12-25`

## Expected vs. Observed
- **Expected:** Pin validated IP for the actual socket connection and reject mixed DNS, IPv6-mapped private, CGNAT, credentials, HTTP, and SSRF redirects.
- **Observed:** Separating DNS validation from socket connection introduced a TOCTOU DNS-rebinding window.

## Root Cause
Standard HTTP client re-resolved hostname at connect time rather than pinning the validated IP.

## Resolution
Implemented pinned-IP HTTPS fetch and strict IPv4/IPv6/CGNAT/redirect validation in 3c34c55520401c61682384a8c3299a93abc5f2ea.

## Regression Test & Prevention Rule
- **Regression Test:** `tests/test_phase_d_hardening.py::test_safe_https_fetch_pins_ip_blocks_rebinding_and_redirect_ssrf`
- **Prevention Rule:** `RULE-PIN-VALIDATED-IP-ANTI-DNS-REBINDING`
- **AGKTI Reference:** `null`
