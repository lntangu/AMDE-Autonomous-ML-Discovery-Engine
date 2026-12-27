# AMDE V8.0.0 — Package Identity, Distribution Profiles & Release Transition Plan

> **Current Artifact Status:** The clean-checkout distribution built from this branch (`amde_automl-7.1.1-py3-none-linux_x86_64.whl` / `amde_automl-7.1.1.tar.gz`) is a **V7.1.1-compatible unified package** carrying `amde` (`7.1.1`), `amde_v75`, and `amde_v8` (`8.0.0rc1`). It is **NOT** an official V8.0.0 release artifact.

Companion layout/manifest proposal: [AMDE_V8_0_MANIFEST_AND_LAYOUT_MIGRATION_PROPOSAL.md](AMDE_V8_0_MANIFEST_AND_LAYOUT_MIGRATION_PROPOSAL.md).

## 1. Exact Root Cause of the 7.1.1 / 8.0.0rc1 Version Split

| Component | Current Value | Location | Reason Unchanged in PR #60 |
|---|---|---|---|
| Distribution name & version | `amde-automl == 7.1.1` | `pyproject.toml:6-7` | Frozen inside immutable V7.1.1 `SHA256SUMS.txt` (`1,274` entries) enforced by `verify_v7_5_provenance.py` |
| V7 compatible runtime | `amde.__version__ == "7.1.1"` | `src/amde/__init__.py:13` | Preserves V7.1.1 API/CLI backward compatibility |
| V8 discovery engine | `amde_v8.__version__ == "8.0.0rc1"` | `src/amde_v8/__init__.py:8` | Next-generation subsystem bundled inside the unified wheel |
| Capability metadata | `amde.core.tabular_automl` version `"7.1.1"` | `src/amde_v8/capability_registry.py:239` | Reflects underlying V7.1.1 tabular engine accurately |
| Base dependencies | Includes `lightgbm`, `xgboost`, `catboost`, `pandas`, `matplotlib` | `pyproject.toml:47-57` | Frozen V7.1.1 base dep set; V8 keeps heavy imports lazy at runtime (`LAZY_HEAVY: []`) |
| `[signing]` extra | `cryptography>=42.0` | `pyproject.toml:80` | Frozen in `pyproject.toml`; upgrade to `>=50.0.0` queued for V8.0.0 bump |

## 2. Target V8.0.0 Release Identity & Three-Profile Packaging Architecture

| Edition / Profile | Target Extra / Dist | Core Dependencies | Optional / Excluded | CLI Entrypoints |
|---|---|---|---|---|
| **CLASSIC** | `amde-automl[v8-classic]` (core `>=8.0.0`) | `numpy>=1.24`, `scikit-learn>=1.3`, `psutil>=5.9` | `[gbdt]` (`lightgbm`, `xgboost`, `catboost`), `[viz]` (`pandas`, `matplotlib`) excluded by default | `amde-v8`, `amde-v75`, `amde` (compat) |
| **AIM Standalone** | `amde-automl[v8-aim]` | stdlib-first minimal core | Zero mandatory GBDT, torch, or transformers | `amde-ultra`, `aim-ultra`, `amde-v8` |
| **FULL Integrated** | `amde-automl[v8-full]` | `numpy>=1.24`, `scikit-learn>=1.3`, `scipy>=1.10`, `psutil>=5.9` | Optional GPU/neural extras: `[full-vision]`, `[full-audio]`, `[gbdt]`, `[openml]`, `[signing]` (`cryptography>=50.0.0`) | All `amde-v8`, `amde-v75`, `amde-ultra`, `amde` |

Compatibility policy:
- Keep `v7.1.1` Git tag and `SHA256SUMS.txt` archival snapshot permanently immutable.
- Optionally publish `amde-automl==7.1.x` only for security fixes on the V7.1.1 line; transition `pyproject.toml` to `8.0.0rc2` → `8.0.0` in a dedicated owner-authorized branch (`chore/v8.0.0-manifest-and-layout-bump`).
- Keep `amde-v8`, `amde-v75`, `amde-ultra`, `amde`, and `amde2` CLI entrypoints intact with explicit version banners (`--version`).

## 3. Exact Transition Steps (Owner-Authorized Follow-On PR)

1. Bump `pyproject.toml` `version` from `"7.1.1"` → `"8.0.0rc2"` (and sync `src/amde_v8/__init__.py`); keep `src/amde/__init__.py` compat marker documented (`V7_COMPAT_VERSION = "7.1.1"`).
2. Move `lightgbm`, `xgboost`, `catboost`, `pandas`, `matplotlib` from base `dependencies` to `[gbdt]`, `[viz]`, `[v7-compat]`.
3. Bump `[signing]` to `cryptography>=50.0.0`, CI build tooling to `setuptools>=84.1.0`, and pin `pillow>=13.1.0` once released upstream.
4. Update `MANIFEST.in` to `prune rust/amde_v75_core/target` so dirty-tree sdists remain compact (`~1.5 MiB`).
5. Generate **new** V8 release manifest (`SHA256SUMS_V8.txt`) + CycloneDX SBOM (`amde_v8_sbom.cdx.json`) from clean checkout with `SOURCE_DATE_EPOCH`.
6. Execute clean offline venv install tests for all three profiles (`CLASSIC`, `AIM`, `FULL`), checking `LAZY_HEAVY: []`, CLI smoke tests, and `pip-audit` + `cargo-audit` scans before any PyPI upload or keyless OIDC Sigstore signing.
