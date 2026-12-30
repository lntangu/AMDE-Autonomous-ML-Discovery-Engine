"""Durable verification of AMDE V7.1 Stable (7.1.1) public release surfaces."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Sequence

try:
    import tomllib  # type: ignore[import-not-found]
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 without tomli
    try:
        import tomli as tomllib  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        tomllib = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_VERSION = "7.1.1"
V8_MANIFEST_MARKER = "manifests/v8.0.0/SHA256SUMS_V8.txt"
V8_EXPECTED_VERSION = "8.0.2.dev0"
V8_PUBLISHED_VERSION = "8.0.1"
PAGES_URL = "https://amde-autonomous-ml-discovery-engine.pages.dev/"
REPO_URL = "https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine"

# Historical documents preserved verbatim as historical evidence and explicitly
# excluded from current-release string convergence checks.
HISTORICAL_ALLOWLIST = (
    "docs/AMDE_V6_",
    "docs/releases/AMDE_5.",
    "docs/releases/AMDE_7.1.0_RELEASE_NOTES.md",
    "docs/ANNOUNCEMENT_V7_ALPHA_INFINITY",
    "docs/V7_ALPHA_COMPARISON.md",
    "docs/v7/",
    "docs/launch/",
    "docs/championship/",
    "docs/historical/v7_alpha/V7_ALPHA_ARCHITECTURE.md",
    "docs/historical/v7_alpha/V7_ALPHA_KNOWN_LIMITATIONS.md",
    "docs/historical/v7_alpha/AMDE_V6_VS_V7_FEATURE_COMPARISON.md",
    "reports/v7/omega_confirmatory_v1.json",
    "results/arena/official/",
)


def _read_text(root: Path, rel: str) -> str:
    path = root / rel
    if not path.is_file():
        raise AssertionError(f"Missing required public surface file: {rel}")
    return path.read_text(encoding="utf-8")


def _load_toml_basic(text: str) -> dict[str, object]:
    """Parse needed [project] / [project.urls] metadata using stdlib when tomllib is absent."""
    if tomllib is not None:
        return tomllib.loads(text)

    project: dict[str, object] = {}
    urls: dict[str, str] = {}
    section = ""
    in_classifiers = False
    classifiers: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if in_classifiers:
            for item in re.findall(r'"([^"]*)"', line):
                classifiers.append(item)
            if "]" in line:
                project["classifiers"] = classifiers
                in_classifiers = False
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            continue
        if "=" not in line:
            continue
        key, val = [part.strip() for part in line.split("=", 1)]
        if section == "project" and key == "classifiers" and val.startswith("["):
            classifiers = re.findall(r'"([^"]*)"', val)
            if "]" in val:
                project["classifiers"] = classifiers
            else:
                in_classifiers = True
            continue
        str_match = re.match(r'^"([^"]*)"', val)
        if not str_match:
            continue
        parsed_val = str_match.group(1)
        if section == "project":
            project[key] = parsed_val
        elif section == "project.urls":
            urls[key] = parsed_val

    project["urls"] = urls
    return {"project": project}


def verify_version_metadata(root: Path) -> list[str]:
    """Verify synchronized 7.1.1 version and public URLs across metadata files."""
    checked: list[str] = []

    is_v8_layout = (root / V8_MANIFEST_MARKER).is_file()
    expected_root_version = V8_EXPECTED_VERSION if is_v8_layout else EXPECTED_VERSION
    py_meta = _load_toml_basic(_read_text(root, "pyproject.toml"))
    proj = py_meta["project"]
    assert proj["version"] == expected_root_version, proj["version"]
    assert "Development Status :: 5 - Production/Stable" in proj["classifiers"]
    assert proj["urls"]["Homepage"] == PAGES_URL, proj["urls"]
    assert REPO_URL in proj["urls"]["Repository"], proj["urls"]
    checked.append("pyproject.toml")

    if is_v8_layout:
        v8_init = _read_text(root, "src/amde_v8/__init__.py")
        assert f'__version__ = "{V8_EXPECTED_VERSION}"' in v8_init, "src/amde_v8/__init__.py"
        assert f'V7_COMPAT_VERSION = "{EXPECTED_VERSION}"' in v8_init, "src/amde_v8/__init__.py"
        checked.append("src/amde_v8/__init__.py")

    nat_meta = _load_toml_basic(_read_text(root, "rust/crates/amde_py/pyproject.toml"))
    nat_proj = nat_meta["project"]
    assert nat_proj["version"] == EXPECTED_VERSION, nat_proj["version"]
    assert nat_proj["urls"]["Homepage"] == PAGES_URL, nat_proj["urls"]
    assert "research/amde-v7-rust-native-acr" not in _read_text(root, "rust/crates/amde_py/pyproject.toml")
    checked.append("rust/crates/amde_py/pyproject.toml")

    cargo_ws = _read_text(root, "rust/Cargo.toml")
    assert f'version = "{EXPECTED_VERSION}"' in cargo_ws, "rust/Cargo.toml"
    checked.append("rust/Cargo.toml")

    cargo_py = _read_text(root, "rust/crates/amde_py/Cargo.toml")
    assert 'homepage = "https://amde-autonomous-ml-discovery-engine.pages.dev/"' in cargo_py
    assert "AMDE 7.1" in cargo_py
    assert "research/amde-v7-rust-native-acr" not in cargo_py
    checked.append("rust/crates/amde_py/Cargo.toml")

    for py_init in ("src/amde/__init__.py", "src/amde/v7/__init__.py"):
        txt = _read_text(root, py_init)
        assert f'__version__ = "{EXPECTED_VERSION}"' in txt, py_init
        checked.append(py_init)

    for cfg_rel in ("config/default.json", "src/amde/data/default.json"):
        cfg = json.loads(_read_text(root, cfg_rel))
        assert cfg["engine_version"] == EXPECTED_VERSION, cfg_rel
        checked.append(cfg_rel)

    for cff_rel in ("CITATION.cff", "docs/CITATION.cff"):
        cff = _read_text(root, cff_rel)
        assert f"version: {EXPECTED_VERSION}" in cff, cff_rel
        assert "date-released: 2026-12-16" in cff, cff_rel
        assert "5.1.1" not in cff and "5.0.0" not in cff, cff_rel
        checked.append(cff_rel)

    return checked


def verify_active_documentation(root: Path) -> list[str]:
    """Verify active V7.1 documentation and forbid known stale current claims."""
    checked: list[str] = []

    is_v8_layout = (root / V8_MANIFEST_MARKER).is_file()
    readme = _read_text(root, "README.md")
    if is_v8_layout:
        assert f"**Current release: AMDE V8.0.1 (`amde-automl=={V8_PUBLISHED_VERSION}`, Git tag `v{V8_PUBLISHED_VERSION}`)**" in readme
        assert f"amde-automl=={V8_PUBLISHED_VERSION}" in readme
    else:
        assert f"**Current release: AMDE V7.1 Stable (`{EXPECTED_VERSION}`)**" in readme
        assert f"amde-automl=={EXPECTED_VERSION}" in readme
    assert PAGES_URL in readme
    assert "Current public release: AMDE V7 Alpha" not in readme
    assert "amde_automl-7.0.0a1" not in readme
    checked.append("README.md")

    nat_readme = _read_text(root, "rust/crates/amde_py/README.md")
    assert f"`amde-v7-native` (`{EXPECTED_VERSION}`)" in nat_readme
    assert f"amde-v7-native=={EXPECTED_VERSION}" in nat_readme
    assert "This is an Alpha component" not in nat_readme
    checked.append("rust/crates/amde_py/README.md")

    rel_notes = _read_text(root, "docs/releases/RELEASE_NOTES.md")
    assert rel_notes.startswith("# AMDE Release Notes Index")
    assert f"Version {EXPECTED_VERSION} (Stable)" in rel_notes
    assert "Historical Archive — Version 2.0.1" in rel_notes
    assert not rel_notes.lstrip().startswith("# AMDE Release Notes — Version 2.0.1")
    checked.append("docs/releases/RELEASE_NOTES.md")

    inst = _read_text(root, "docs/INSTALLATION.md")
    assert f"amde-automl=={EXPECTED_VERSION}" in inst
    assert f"amde-v7-native=={EXPECTED_VERSION}" in inst
    assert "amde-automl==6.0.0" in inst
    assert "amde-automl==5.0.1" not in inst
    checked.append("docs/INSTALLATION.md")

    gs = _read_text(root, "docs/GETTING_STARTED.md")
    assert f"AMDE V7.1 Stable (`{EXPECTED_VERSION}`)" in gs
    assert f"amde-automl=={EXPECTED_VERSION}" in gs
    assert "amde-v7 --version" in gs
    checked.append("docs/GETTING_STARTED.md")

    gs_vi = _read_text(root, "docs/GETTING_STARTED_VI.md")
    assert f"AMDE V7.1 Stable (`{EXPECTED_VERSION}`)" in gs_vi
    assert f"amde-automl=={EXPECTED_VERSION}" in gs_vi
    assert "amde_automl-7.0.0a1" not in gs_vi
    checked.append("docs/GETTING_STARTED_VI.md")

    ug = _read_text(root, "docs/USER_GUIDE.md")
    assert "AMDERegressor" in ug
    assert f"amde-automl=={EXPECTED_VERSION}" in ug
    assert "amde-v7 --version" in ug
    checked.append("docs/USER_GUIDE.md")

    faq = _read_text(root, "docs/FAQ.md")
    assert "AMDERegressor" in faq
    assert "omega_confirmatory_v2_frozen_lr.json" in faq
    assert f"amde-v7-native=={EXPECTED_VERSION}" in faq
    checked.append("docs/FAQ.md")

    arch = _read_text(root, "docs/architecture/ARCHITECTURE.md")
    assert f"AMDE V7.1 Stable, `{EXPECTED_VERSION}`" in arch
    assert "Current implementation baseline:** AMDE V7 Alpha Infinity" not in arch
    checked.append("docs/architecture/ARCHITECTURE.md")

    rn_710 = _read_text(root, "docs/releases/AMDE_7.1.0_RELEASE_NOTES.md")
    assert PAGES_URL in rn_710
    assert "AMDEClassifier(time_budget=15" in rn_710
    checked.append("docs/releases/AMDE_7.1.0_RELEASE_NOTES.md")

    rn_711 = _read_text(root, "docs/releases/AMDE_7.1.1_RELEASE_NOTES.md")
    assert PAGES_URL in rn_711
    assert EXPECTED_VERSION in rn_711
    checked.append("docs/releases/AMDE_7.1.1_RELEASE_NOTES.md")

    return checked


def verify_web_portal_surface(root: Path) -> list[str]:
    """Verify static website/PWA assets reflect AMDE V7.1 Stable (7.1.1)."""
    checked: list[str] = []

    index_html = _read_text(root, "web/index.html")
    assert f"AMDE V7.1 Stable ({EXPECTED_VERSION})" in index_html
    assert f"amde-automl=={EXPECTED_VERSION}" in index_html
    assert f"amde-v7-native=={EXPECTED_VERSION}" in index_html
    assert "AMDERegressor" in index_html
    assert 'id="v7-1-confirmatory"' in index_html
    assert f"releases/tag/v{EXPECTED_VERSION}" in index_html
    assert "amde-automl==6.0.0" not in index_html
    assert "releases/tag/v6.0.0" not in index_html
    assert "Classification only in v6.0.0" not in index_html
    assert 'style="' not in index_html
    checked.append("web/index.html")

    html_404 = _read_text(root, "web/404.html")
    assert EXPECTED_VERSION in html_404
    assert "v6.0.0" not in html_404
    assert 'style="' not in html_404
    checked.append("web/404.html")

    manifest = json.loads(_read_text(root, "web/manifest.webmanifest"))
    assert EXPECTED_VERSION in manifest["name"]
    assert "v6" not in manifest["short_name"].lower()
    checked.append("web/manifest.webmanifest")

    sw_js = _read_text(root, "web/sw.js")
    assert "amde-v7-1-" in sw_js
    assert "./data/v7_1_confirmatory.json" in sw_js
    assert "arena_leaderboard.json" not in sw_js
    checked.append("web/sw.js")

    web_readme = _read_text(root, "web/README.md")
    assert f"AMDE V7.1 Stable (`{EXPECTED_VERSION}`)" in web_readme
    assert "v7_1_confirmatory.json" in web_readme
    checked.append("web/README.md")

    demo_runs = json.loads(_read_text(root, "web/data/demo_runs.json"))
    assert demo_runs["version"] == EXPECTED_VERSION
    assert "tabular_quickstart_run" in demo_runs
    assert "tabular_regression_quickstart_run" in demo_runs
    checked.append("web/data/demo_runs.json")

    v71_web = json.loads(_read_text(root, "web/data/v7_1_confirmatory.json"))
    src_bytes = (root / "reports" / "v7" / "omega_confirmatory_v2_frozen_lr.json").read_bytes().replace(b"\r\n", b"\n")
    assert v71_web["version"] == EXPECTED_VERSION
    assert v71_web["cuda_used"] is False
    assert v71_web["source_provenance"]["source_sha256"] == hashlib.sha256(src_bytes).hexdigest()
    assert len(v71_web["human_baselines"]) == 9
    checked.append("web/data/v7_1_confirmatory.json")

    return checked


def verify_notebooks(root: Path) -> list[str]:
    """Verify active notebooks use 7.1.1 install guidance without stale branches."""
    checked: list[str] = []
    notebook_paths = (
        "notebooks/AMDE_Colab_Quickstart.ipynb",
        "notebooks/AMDE_Kaggle_Tabular_Quickstart.ipynb",
        "notebooks/AMDE_Real_World_Demo.ipynb",
    )
    for rel in notebook_paths:
        txt = _read_text(root, rel)
        json.loads(txt)  # Validate valid JSON structure
        assert "amde-automl==6.0.0" not in txt, rel
        assert "research/amde-v7-rust-native-acr" not in txt, rel
        assert "release-amde-final" not in txt, rel
        if rel != "notebooks/AMDE_Real_World_Demo.ipynb":
            assert f"amde-automl=={EXPECTED_VERSION}" in txt, rel
            assert f"amde-v7-native=={EXPECTED_VERSION}" in txt, rel
        checked.append(rel)
    return checked


def verify_workflows(root: Path) -> list[str]:
    """Verify PyPI OIDC workflow filename preservation and v7.1.1 tag boundaries."""
    checked: list[str] = []

    v7_pub = _read_text(root, ".github/workflows/publish-v7-alpha.yml")
    assert f'"v{EXPECTED_VERSION}"' in v7_pub
    assert "release/amde-v7-1-publication-polish" in v7_pub
    checked.append(".github/workflows/publish-v7-alpha.yml")

    ci_yml = _read_text(root, ".github/workflows/ci.yml")
    assert f"amde.__version__ == '{EXPECTED_VERSION}'" in ci_yml

    v6_pub = _read_text(root, ".github/workflows/publish-pypi.yml")
    assert "'v6.*'" in v6_pub
    assert not re.search(r"v7\.1\.0", v6_pub)
    checked.append(".github/workflows/publish-pypi.yml")

    return checked


def run_all_checks(root: Path = ROOT) -> dict[str, list[str]]:
    """Run all V7.1 public release surface checks and return verified sections."""
    return {
        "metadata": verify_version_metadata(root),
        "documentation": verify_active_documentation(root),
        "notebooks": verify_notebooks(root),
        "web": verify_web_portal_surface(root),
        "workflows": verify_workflows(root),
    }


def main(argv: Sequence[str] | None = None) -> int:
    _ = argv
    summary = run_all_checks(ROOT)
    total = sum(len(v) for v in summary.values())
    print(f"V7_1_PUBLIC_SURFACE_VERIFY PASS: {total} active surfaces checked (allowlist={len(HISTORICAL_ALLOWLIST)} prefixes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
