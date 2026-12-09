# AMDE v6.0.0b1 Security & Privacy Architecture

## 1. Execution Threat Model (`AlgIR` vs Public Web)

- **No Arbitrary `eval`/`exec`:** Candidate optimizers are strictly typed AST trees (`AlgIRNode`) restricted to 22 bounded NumPy primitives, max depth `6`, max nodes `24` per expression, overflow cap `1e6`, and safe positive division.
- **Process Sandbox (`amde.v6.sandbox`):** Spawn-isolated subprocess worker enforces strict wall-clock timeouts with forced terminate/kill on candidate verification.
- **Zero Remote Code Execution in `web/`:** The Cloudflare Pages Free PWA (`web/`) serves purely static HTML/CSS/JS/JSON assets and precomputed artifacts. Visitors cannot upload scripts, trigger server-side Python jobs, or reach any local PC/WSL host.
- **Strict HTTP Security Headers (`web/_headers`):**
  - `Content-Security-Policy: default-src 'self'; script-src 'self'; style-src 'self'; ... frame-ancestors 'none'; form-action 'none'`
  - `X-Content-Type-Options: nosniff`
  - `X-Frame-Options: DENY`
  - `Referrer-Policy: no-referrer`
  - `Permissions-Policy: geolocation=(), camera=(), microphone=(), payment=(), usb=(), interest-cohort=()`

## 2. Privacy & Data Retention Policy

- **Zero Personal Data Collection:** No accounts, analytics beacons, tracking cookies, phone numbers, IP logging scripts, or location requests exist in `amde.v6` or `web/`.
- **Local PWA Cache Retention:** Offline assets cached by `web/sw.js` remain solely inside the user's browser storage and are removed immediately if site storage is cleared.
- **Public Bug Reports:** Bug reports submitted to GitHub Issues follow standard public GitHub issue retention and must never include credentials, tokens, or sensitive local data.
