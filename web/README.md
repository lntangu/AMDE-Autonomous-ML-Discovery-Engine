# AMDE v6.0.0b1 Public Beta Static PWA (`web/`)

This directory contains the 100% static, zero-backend-execution Progressive Web App (PWA) for AMDE `6.0.0b1` designed for **Cloudflare Pages Free** (or GitHub Pages Free).

## Cloudflare Pages Free Tier Limits & Architecture Choice

Reference: https://developers.cloudflare.com/pages/platform/limits/

- **Cost:** `$0 / month` — purely static HTML/CSS/JS/JSON assets (no Cloudflare Workers or Pages Functions invoked).
- **Static Bandwidth & Requests:** Unlimited on the Free plan.
- **Builds:** Up to 500 builds/month, 1 concurrent build, 20-minute build timeout.
- **Files / Size:** Up to 20,000 files per site, 25 MiB max per asset. Our entire `web/` bundle is under 20 files and under 200 KiB.
- **Security & Privacy:** Strictly zero remote Python execution, zero arbitrary code upload, zero tracking cookies, zero personal data collection, strict CSP via `web/_headers`.

## Regenerate Verified Data & Verify Locally

```bash
python3 scripts/v6/export_web_data.py
python3 scripts/v6/verify_web_pwa.py
```

## Owner Setup for Cloudflare Pages Free (Git Integration)

1. Cloudflare Dashboard -> Workers & Pages -> Create -> Pages -> Connect to Git -> select `lntangu/AMDE-Autonomous-ML-Discovery-Engine`.
2. Production branch: `release-amde-automl` (or preview branch `research/amde-v6-public-beta`).
3. Build command: *(leave empty — prebuilt static assets)*; Build output directory: `web`.
4. Confirm Free plan ($0) and disable any optional paid add-ons.
