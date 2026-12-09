# AMDE v6.0.0 Static PWA (`web/`)

This directory contains the 100% static, zero-backend-execution Progressive Web App (PWA) for AMDE **`6.0.0` Stable** deployed at `https://amde-autonomous-ml-discovery-engine.pages.dev/` on **Cloudflare Pages Free**.

## Cloudflare Pages Free Tier Limits & Browser Payload Architecture

Reference: https://developers.cloudflare.com/pages/platform/limits/

- **Cost:** `$0 / month` — purely static HTML/CSS/JS/JSON assets (zero Cloudflare Workers or Pages Functions invoked; optional AI Studio React/Firebase/Gemini/Sheets integrations are not deployed here).
- **Static Bandwidth & Requests:** Unlimited on the Free plan.
- **Compact Browser Display Payload:** Browser clients fetch and cache `web/data/demo_runs.json` (~5 KiB), `web/data/research_results.json` (~22 KiB), and the compact derived `web/data/arena_display.json` (~84 KiB, with cryptographic SHA-256 provenance pointing to `web/data/arena_leaderboard.json` and all 9 `results/arena/official/*/manifest.json` bundles). The full `8.7 MiB` `web/data/arena_leaderboard.json` archive stays in `web/data/` for CI/CLI parity and is **not** downloaded or precached by `web/app.js` or `web/sw.js`.
- **Security & Privacy:** Strictly zero remote Python execution, zero arbitrary code upload, zero tracking cookies, zero personal data collection, strict CSP via `web/_headers` (`script-src 'self'; style-src 'self'`).

## Regenerate Verified Data & Verify Locally

```bash
python3 scripts/v6/export_demo_runs.py
python3 scripts/v6/export_web_data.py
python3 scripts/v6/verify_web_pwa.py
```

## Owner Setup for Cloudflare Pages Free (Git Integration)

1. Cloudflare Dashboard -> Workers & Pages -> Create -> Pages -> Connect to Git -> select `lntangu/AMDE-Autonomous-ML-Discovery-Engine`.
2. Production branch: `release-amde-automl`.
3. Build command: *(leave empty — prebuilt static assets)*; Build output directory: `web`.
4. Confirm Free plan (`$0`) and disable any optional paid add-ons.
