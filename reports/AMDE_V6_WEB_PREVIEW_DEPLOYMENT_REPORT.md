# AMDE V6 Public Web Preview Deployment & Cross-Device QA Report

**Classification:** `DEPLOYED — AUTOMATED QA COMPLETE — PHYSICAL DEVICE QA PENDING`  
**Repository:** `lntangu/AMDE-Autonomous-ML-Discovery-Engine`  
**Pull Request:** [`PR #17`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/pull/17) (`open`, `merged=false`, `mergeable=true`)  
**Preview Branch:** `research/amde-v6-public-beta`  
**Production Branch (Untouched):** `release-amde-automl` (`9a147e7f792370d25e988fdafcb7f48920fccb1e`)  
**Verified Preview Commit (`a002861`):** `a0028615b8a7dc4a603e8329da9473f637fe89bf` (preceded by `0abcd0d3be9999c0e7d1b9c3f78775c8ef4aa6f7`, `6291e86c638675185244a747f3a292b7ee2aa59c`)

---

## 1. Hosting Architecture & Isolation Verification

- **Platform:** Cloudflare Pages Free (`$0 / month`, unlimited static bandwidth/requests, 0 Workers compute).
- **Working Git-Integrated Pages Project:** `amde`
  - **Production branch:** `release-amde-automl` (zero `web/` directory; `https://amde.pages.dev/` returns `HTTP/2 404`, proving production isolation).
  - **Preview branch:** `research/amde-v6-public-beta`
  - **Root directory:** `/` | **Build command:** *(empty)* | **Build output directory:** `web`
- **Live Verified Preview Deployments (Project `amde`):**
  - **Commit `a0028615b8a7dc4a603e8329da9473f637fe89bf`** (Deployed `2026-12-08T05:03Z`):
    - **Deployment ID:** `af84da47-0a5c-42f2-81e1-2005e3421481`
    - **Unique Preview URL:** `https://af84da47.amde.pages.dev` (`HTTP/2 200`, `x-robots-tag: noindex`)
    - **Branch Preview Alias:** `https://research-amde-v6-public-beta.amde.pages.dev` (`HTTP/2 200`, `x-robots-tag: noindex`)
  - **Commit `0abcd0d3be9999c0e7d1b9c3f78775c8ef4aa6f7`** (Deployed `2026-12-08T04:56:58Z`):
    - **Deployment ID:** `f3c0fde2-5599-48f7-9338-dfb423caf46b`
    - **Unique Preview URL:** `https://f3c0fde2.amde.pages.dev`
- **Other Sibling Cloudflare Integrations Observed on Repo (Untouched):**
  - `Cloudflare Pages: amde-autonomous-ml-discovery-engine`: serves repo root `/` instead of `web/` (`https://b322f2cd.amde-autonomous-ml-discovery-engine.pages.dev/` returns `HTTP/2 404` while `/web/` returns `HTTP/2 200`).
  - `Workers Builds: amde-v6-web-preview` & `Workers Builds: amde-autonomous-ml-discovery-engine`: failed because they are Cloudflare Workers Builds projects requiring a `wrangler` Worker configuration rather than static Pages output. Not deleted or modified per non-destructive policy.

---

## 2. Frontend Architecture & Pre-Deployment Defects Resolved

`web/` (`70.4 KiB` served across 12 verified routes, zero build step, zero third-party requests) is a pure static vanilla HTML5/CSS3/ES6 PWA reading pre-exported Campaign 2 data ([`research_results.json`](../web/data/research_results.json)).

Pre-deployment, visual, and first-load live Preview QA identified and fixed eight genuine bugs on `research/amde-v6-public-beta`:
1. **Non-RFC-8259 JSON Crash (`export_web_data.py` & `research_results.json`):** Python `json.dumps()` emitted bare `Infinity` at `.experiment2.selected_champion.ood_per_task.OOD1_highdim_quad.final_loss`, causing `Response.json()` `SyntaxError` across Chromium, Firefox, and WebKit. Sanitized non-finite floats cleanly to RFC 8259 strings (`"Infinity"`) with `allow_nan=False` without touching immutable `research/v6/artifacts/*`, and enforced `parse_constant` rejection in [`verify_web_pwa.py`](../scripts/v6/verify_web_pwa.py).
2. **CSP Inline-Style Violations (`index.html`, `404.html`, `styles.css`):** Replaced 6 inline `style="..."` attributes with CSS classes (`.mt-1`, `.mt-lg`, `.ml-sm`, `.page-404`) so `style-src 'self'` enforces with zero CSP violations.
3. **Invalid `_headers` Syntax (`web/_headers`):** Removed trailing `*/` (invalid in Cloudflare `_headers`) and deprecated `interest-cohort=()`, and added `Cache-Control: no-cache` on `/sw.js` plus `Content-Type: application/manifest+json; charset=utf-8` on `/manifest.webmanifest`.
4. **Nested 404 Asset & Link Breakage (`web/404.html`):** Switched `./styles.css` and `./index.html` to root-relative `/styles.css` and `/` so unknown nested routes render dark-slate styling and link home cleanly.
5. **Responsive & Safe-Area Fixes (`web/styles.css`, `web/index.html`):** Added `viewport-fit=cover`, `env(safe-area-inset-*)`, `position: static` topbar below `720px`, `scroll-margin-top` above `720px`, `min-width: 0` on grid/cards, `max-width: 100%` on `select`, `overflow-wrap: anywhere` for 64-char SHA-256 digests, `tabindex="0"` on scrollable `.table-wrap`, `prefers-reduced-motion: reduce`, and `<code>amde-v6</code>` formatting.
6. **PWA Cache & Update Lifecycle (`web/sw.js`, `web/app.js`):** Switched HTML/index/JSON to network-first (caching `res.ok` only), bumped cache to `amde-v6-beta-v2` with `SKIP_WAITING` messaging for `#sw-reload-btn`, added legacy clipboard fallback + explicit error text on `.copy-btn`, and added empty-state handling for `#sample-select`.
7. **`[hidden]` Button Precedence (`web/styles.css`):** External visual screenshot inspection on `f3c0fde2` revealed `.btn { display: inline-flex; }` overrode browser `[hidden]`, rendering `#pwa-install-btn` visibly even without `beforeinstallprompt`. Fixed with `[hidden] { display: none !important; }` (verified fixed visually on `af84da47`).
8. **First-Visit Service Worker Unprompted Reload (`web/app.js`):** On a first-time visit (`navigator.serviceWorker.controller === null`), `sw.js` activated and called `self.clients.claim()`, firing `controllerchange` and causing `app.js` to trigger an unrequested `window.location.reload()` mid-load. Added a `hadController` guard in `app.js` so `controllerchange` ignores the initial claim and reloads only when replacing an existing active controller.

---

## 3. Feature & Capability Inventory (Strict Honesty Audit)

| Category | Feature | File(s) | Data Source | Backend Needed | Behavior & Known Limitations |
|---|---|---|---|---|---|
| **FULLY IMPLEMENTED** | Static landing, overview, SDK/CLI install snippets, compatibility matrix, limitations & privacy policy | `web/index.html`, `web/styles.css` | Static HTML | No | Renders immediately; also readable with JavaScript disabled via `<noscript>` notice. |
| **FULLY IMPLEMENTED** | Campaign 2 Verified Results Dashboard (KPIs, 8-method Exp 1 ablation table, 9-baseline Exp 2 sealed OOD table) | `web/app.js`, `web/data/research_results.json` | Pre-exported from immutable `research/v6/artifacts/*` | No | Fetches static JSON on load; zero server computation. |
| **FULLY IMPLEMENTED** | Safe Precomputed Discovery Workflow Explorer (`#sample-select` switching across 3 traces) | `web/app.js`, `web/data/research_results.json` | Static precomputed traces (seeds `11`, `23`, `37`) | No | Displays canonical `AlgIR` rules, SHA-256 hash, fitness & frozen LR; explicitly labeled precomputed. |
| **FULLY IMPLEMENTED** | Install command clipboard copy button (`.copy-btn`) | `web/app.js` | `data-copy` attribute | No | Uses Clipboard API in secure context with off-screen `execCommand` fallback and failure notice. |
| **FULLY IMPLEMENTED** | Service Worker offline caching & update prompt (`amde-v6-beta-v2`) | `web/sw.js`, `web/app.js` | Origin static shell (`10` assets cached) | No | Offline reload verified on Chromium/Chrome/Edge (`8` Exp 1 rows rendered); `#sw-reload-btn` triggers `SKIP_WAITING`. |
| **FULLY IMPLEMENTED** | Custom 404 fallback page | `web/404.html` | Static HTML + `/styles.css` | No | Served by Cloudflare Pages at `HTTP/2 404` on nonexistent routes. |
| **PARTIALLY IMPLEMENTED** | In-page PWA Install button (`#pwa-install-btn`) | `web/app.js`, `web/index.html` | Browser `beforeinstallprompt` event | No | Remains hidden (`display: none !important`) on Firefox, Safari, and desktop contexts until browser fires `beforeinstallprompt`; iOS relies on native Share -> Add to Home Screen. |
| **NOT IMPLEMENTED** | Live browser/server execution of AMDE v5 AutoML or AMDE v6 `SE_QDM_Engine` | `src/amde/` (Python SDK/CLI only) | N/A | Yes (local Python or external compute server — intentionally omitted) | Portal explicitly states zero remote Python execution; users run experiments locally via `pip install --pre "amde-automl==6.0.0b1"`. |

---

## 4. Cross-Browser & Live Preview QA Results (`amde.pages.dev` Previews)

Every browser engine listed below passes on the final fixed bundle with zero retries needed once the first-visit `controllerchange` guard in `web/app.js` was applied.

| Browser / Engine | Context Classification | Status | Console / Page / CSP Errors | Interactive Explorer, Anchor Nav & Nested 404 | PWA / Offline Reload |
|---|---|---|---|---|---|
| **Playwright Chromium** | Automated headless Chromium (`1243`, Windows host) | **PASS** | `0` / `0` / `0` | Pass (`11` routes 200, `404` dark-slate) | Pass (`amde-v6-beta-v2`, `10` cached, `8` offline rows) |
| **Playwright Firefox** | Automated headless Firefox (`1543`, Windows host) | **PASS** | `0` / `0` / `0` | Pass (`11` routes 200, `404` dark-slate) | Not run in headless FF runner (Chromium-family verified) |
| **Playwright WebKit** | Automated headless WebKit (`2359`, Windows host; **not** physical iOS Safari) | **PASS** | `0` / `0` / `0` | Pass (`11` routes 200, `404` dark-slate; `.skip-link` focus verified via `.focus()`) | Not run in headless WK runner |
| **Windows Desktop Chrome** | Real installed Windows `chrome.exe` (`channel="chrome"`) | **PASS** | `0` / `0` / `0` | Pass (`11` routes 200, `404` dark-slate) | Pass (`amde-v6-beta-v2`, `10` cached, `8` offline rows) |
| **Windows Desktop Edge** | Real installed Windows `msedge.exe` (`channel="msedge"`) | **PASS** | `0` / `0` / `0` | Pass (`11` routes 200, `404` dark-slate) | Pass (`amde-v6-beta-v2`, `10` cached, `8` offline rows) |
| **External Browser Visual Check** | Built-in browser context (`af84da47` + `research-amde-v6-public-beta` alias) | **PASS** | `0` | Verified hero screenshot (`#pwa-install-btn` hidden), 8 Exp 1 rows, 9 Exp 2 rows, 3 sample traces | Verified |
| **Physical Android / iOS / Tablet** | Real physical mobile/tablet hardware | **PENDING** | — | Not available in automated environment | Pending real-device A2HS / install test |

---

## 5. Responsive Viewport Matrix (`https://af84da47.amde.pages.dev`, Emulated Viewports)

All 8 viewports passed across Chromium, Firefox, WebKit, Windows Chrome, and Windows Edge with **zero horizontal overflow**, **zero clipped hero headings**, **zero touch targets under 44px**, and **150% (`910x512`) + 200% (`683x384`) zoom reflow PASS**:

| Class | Viewport | `scrollWidth` / `innerWidth` | Horizontal Overflow | `.topbar` Behavior (`height`) | Clipped Content | Touch Targets `< 44px` |
|---|---|---|---|---|---|---|
| Small mobile | `320 x 568` | `320 / 320` | `false` | `static` (`224.2 px`) | `false` | `0` |
| Common mobile | `360 x 800` | `360 / 360` | `false` | `static` (`224.2 px`) | `false` | `0` |
| Modern mobile | `390 x 844` | `390 / 390` | `false` | `static` (`224.2 px`) | `false` | `0` |
| Large mobile | `430 x 932` | `430 / 430` | `false` | `static` (`174.6 px`) | `false` | `0` |
| Tablet portrait | `768 x 1024` | `768 / 768` | `false` | `sticky` (`174.6 px`) | `false` | `0` |
| Tablet landscape | `1024 x 768` | `1024 / 1024` | `false` | `sticky` (`125.0 px`) | `false` | `0` |
| Laptop | `1366 x 768` | `1366 / 1366` | `false` | `sticky` (`69.0 px`) | `false` | `0` |
| Desktop | `1920 x 1080` | `1920 / 1920` | `false` | `sticky` (`69.0 px`) | `false` | `0` |

---

## 6. Performance, PWA & Security Audit (Measured on Live Preview URL)

### 6.1 Measured Performance (`https://af84da47.amde.pages.dev`, Uncached First Load at `1366x768`)
- **Playwright Chromium:** `domContentLoaded = 118 ms`, `load = 124 ms`, `FCP = 148 ms`, `LCP = 148 ms`, `CLS = 0`, `resourceCount = 5`, `totalTransferBytes = 18,960 B`, third-party requests = `0`.
- **Windows Desktop Chrome:** `domContentLoaded = 106 ms`, `load = 113 ms`, `FCP = 136 ms`, `LCP = 136 ms`, `CLS = 0`, `resourceCount = 6`, `totalTransferBytes = 18,960 B`, third-party requests = `0`.
- **Windows Desktop Edge:** `domContentLoaded = 140 ms`, `load = 148 ms`, `FCP = 172 ms`, `LCP = 172 ms`, `CLS = 0`, `resourceCount = 6`, `totalTransferBytes = 18,960 B`, third-party requests = `0`.

### 6.2 Live HTTP Headers & Security Verification (`curl -sSI https://af84da47.amde.pages.dev`)
- `/` (`HTTP/2 200`), `/sw.js` (`HTTP/2 200`, `cache-control: no-cache`), `/manifest.webmanifest` (`HTTP/2 200`, `content-type: application/manifest+json; charset=utf-8`), `/data/research_results.json` (`HTTP/2 200`), `/nonexistent/nested/route` (`HTTP/2 404`, `cache-control: no-store`).
- Enforced security headers observed live on Cloudflare edge:
  - `content-security-policy: default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; manifest-src 'self'; worker-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'; form-action 'none'`
  - `x-frame-options: DENY`
  - `x-content-type-options: nosniff`
  - `referrer-policy: no-referrer`
  - `permissions-policy: geolocation=(), camera=(), microphone=(), payment=(), usb=()`
  - `x-robots-tag: noindex` (automatically applied by Cloudflare Pages on `.pages.dev` Previews)
- Zero secrets, zero API tokens, zero source maps, zero `/mnt/` or `/home/` path leaks, and zero third-party requests.

---

## 7. Remaining Physical-Device QA Checklist (Required Before Production Sign-Off)

Because physical mobile/tablet hardware was not attached in this automated session, manual checks remain pending on:
1. **Device 2 — Modern Android Phone (Chrome):** Real touch interaction, portrait/landscape switch, Chromium "Install app" PWA prompt & standalone launch, safe-area inset check.
2. **Device 3 — Older / Lower-Resource Android Phone (Chrome):** Real mobile CPU/RAM load speed, table horizontal touch scrolling, touch-target usability, slow-network (`3G`) behavior & offline SW launch.
3. **Device 4 — iPhone (Actual iOS Safari):** iOS Safari viewport height (`dvh`/toolbars), safe-area notch/home-indicator insets, "Share -> Add to Home Screen" standalone launch, anchor scrolling.
4. **Device 5 — Tablet (iPad Safari / Android Tablet Chrome):** Portrait `768x1024` vs landscape `1024x768` grid transitions and sticky header ergonomics.

---

## 8. Reproducible Verification Commands

```bash
python3 scripts/v6/export_web_data.py
python3 scripts/v6/verify_web_pwa.py
python3 scripts/generate_manifest.py
python3 scripts/verify_manifest.py
```

PR #17 remains open and unmerged; `release-amde-automl` remains untouched at `9a147e7f792370d25e988fdafcb7f48920fccb1e`.
