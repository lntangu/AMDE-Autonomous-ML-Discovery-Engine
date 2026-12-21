# AMDE Official Brand Identity Specification

This document defines the single authoritative visual symbol for **AMDE** (Autonomous Machine Learning Discovery Engine).

## Files

| File | Role | Format / Size |
|---|---|---|
| `assets/branding/amde-symbol.svg` | **Authoritative master vector** | SVG (`viewBox="0 0 1000 1000"`, transparent background) |
| `assets/branding/amde-symbol.png` | Raster preview & avatar-compatible export (derived from master SVG) | PNG (`512 × 512`, `#000000` on `#FFFFFF`) |
| `assets/branding/amde-social-preview.png` | Repository social-preview artwork (derived from master SVG) | PNG (`1280 × 640`, `#FFFFFF` on `#000000`) |

All raster assets are rendered directly from `assets/branding/amde-symbol.svg`. Do not redraw the symbol independently in other formats.

## Monochrome Specification

- **Foreground (light surfaces):** `#000000`
- **Foreground (dark surfaces):** `#FFFFFF`
- **Color rule:** Strict pure monochrome only. No gradients, neon colors, glow, shadows, 3D effects, or embedded text/wordmark.
- **Dark-mode behavior:** The master SVG uses `#000000` as its attribute fallback and includes `@media (prefers-color-scheme: dark)` to switch `.amde-mark` to `#FFFFFF` automatically in supporting viewers.

## Geometry & Optical Balance

Defined on `viewBox="0 0 1000 1000"` centered at `(500, 500)`:

- **Outer envelope:** `720 × 720` (`[140, 860] × [140, 860]`), giving `140` units (`14%`) of built-in margin on every side.
- **Boundary arms (`#arm-upper-left`, `#arm-lower-right`):** Exact 180° rotational symmetry ($C_2$) around `(500, 500)`, with wall thickness `144` units (`720 / 5`).
- **Diagonal discovery channel:** Uniform 45° cut through the outer envelope centered on `x + y = 1000`, with perpendicular channel width `144` units (matching the arm wall thickness; coordinates rounded to `0.001` units).
- **Central core (`#invariant-core`):** Solid `176 × 176` square centered at `(500, 500)` (`[412, 588]`), leaving `128` units of void to the inner arm walls. The core is optically enlarged relative to the `144`-unit structural module so it balances the visual mass of the two enclosing arms.

## Clear Space & Sizing

- **Clear space:** Maintain at least `14%` of the symbol's rendered width/height clear on all four sides (already built into the `1000 × 1000` master `viewBox`).
- **Minimum verified size:** `16 × 16 px` (verified in both black-on-white and white-on-black).
- **Aspect ratio:** Always preserve `1:1` scaling; never stretch, skew, outline, or apply drop shadows.

## Manual GitHub Settings

Committing files under `assets/branding/` does **not** automatically update GitHub UI metadata:

- **Repository Social Preview:** Upload `assets/branding/amde-social-preview.png` at *Repository → Settings → General → Social preview → Edit → Upload an image*.
- **Account / Organization Avatar:** Upload `assets/branding/amde-symbol.png` at *GitHub Settings → Public profile (or Organization Settings → General) → Profile picture*.
