"""Post-V8.0.1 closure regressions: SBOM runtime reachability & release tag signing gate."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script(rel: str, name: str):
    path = REPO_ROOT / rel
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeMeta(dict):
    def get_all(self, key: str):
        val = super().get(key)
        if val is None:
            return []
        return val if isinstance(val, list) else [val]


class _FakeDist:
    def __init__(self, name: str, version: str, requires: list[str] | None = None, lic: str = "MIT") -> None:
        self.metadata = _FakeMeta({"Name": name, "License-Expression": lic})
        self.version = version
        self.requires = requires or []


class TestPostV801Closure(unittest.TestCase):
    def test_sbom_retains_runtime_required_packages_and_excludes_build_only_tools(self) -> None:
        sec = _load_script("scripts/security_supply_chain_audit.py", "amde_sec_audit_v801_post")
        fake_dists = [
            _FakeDist("amde-automl", "8.0.1", []),
            _FakeDist("matplotlib", "3.11.2", ["packaging>=20.0"]),
            _FakeDist("openml", "0.15.2", ["requests", "packaging"]),
            _FakeDist("requests", "2.34.2", ["urllib3<3,>=1.26", "certifi>=2023.5.7", "idna<4", "charset_normalizer<4"]),
            _FakeDist("urllib3", "2.8.1", []),
            _FakeDist("certifi", "2026.11.20", []),
            _FakeDist("idna", "3.22", []),
            _FakeDist("charset-normalizer", "3.5.3", []),
            _FakeDist("packaging", "26.4", []),
            _FakeDist("torch", "2.16.0", ["setuptools>=77.0.3"]),
            _FakeDist("setuptools", "84.2.1", []),
            # Unreachable build/audit tools must stay excluded.
            _FakeDist("pip", "26.3.1", []),
            _FakeDist("wheel", "0.45.1", []),
            _FakeDist("build", "1.2.2.post1", ["packaging>=24.0"]),
            _FakeDist("pip-audit", "2.10.1", ["rich"]),
            _FakeDist("rich", "14.0.0", []),
            _FakeDist("cyclonedx-python-lib", "9.0.0", []),
            _FakeDist("pytest", "9.1.1", []),
        ]
        with mock.patch("importlib.metadata.distributions", return_value=fake_dists):
            with mock.patch("importlib.metadata.version", return_value="8.0.1"):
                sbom = sec.build_sbom(REPO_ROOT, exclude_build_tools=True)

        by_name = {c["name"].lower(): c for c in sbom["components"]}
        for required_rt in ("matplotlib", "openml", "packaging", "requests", "urllib3", "certifi", "idna", "charset-normalizer", "torch", "setuptools"):
            self.assertIn(required_rt, by_name, f"Runtime-required {required_rt!r} was dropped from SBOM")
        for build_only in ("pip", "wheel", "build", "pip-audit", "rich", "cyclonedx-python-lib", "pytest"):
            self.assertNotIn(build_only, by_name, f"Build/audit-only {build_only!r} leaked into runtime SBOM")

        # Verify retained marker & dependency edge matplotlib -> packaging
        pkg_props = {p["name"]: p["value"] for p in by_name["packaging"]["properties"]}
        self.assertEqual(pkg_props.get("amde:retained_from_build_list"), "runtime_required")
        deps_map = {d["ref"]: d["dependsOn"] for d in sbom["dependencies"]}
        self.assertIn("pkg:pypi/packaging@26.4", deps_map["pkg:pypi/matplotlib@3.11.2"])
        self.assertIn("pkg:pypi/requests@2.34.2", deps_map["pkg:pypi/openml@0.15.2"])
        self.assertIn("pkg:pypi/setuptools@84.2.1", deps_map["pkg:pypi/torch@2.16.0"])

        # Classic runtime without matplotlib/openml/torch must NOT include packaging/setuptools.
        classic_dists = [
            _FakeDist("amde-automl", "8.0.1", []),
            _FakeDist("numpy", "2.3.0", []),
            _FakeDist("scikit-learn", "1.10.0", ["numpy>=1.24", "scipy>=1.10"]),
            _FakeDist("scipy", "1.16.0", ["numpy>=1.24"]),
            _FakeDist("psutil", "7.0.0", []),
            _FakeDist("packaging", "26.4", []),
            _FakeDist("pip", "26.3.1", []),
            _FakeDist("setuptools", "84.2.1", []),
        ]
        with mock.patch("importlib.metadata.distributions", return_value=classic_dists):
            with mock.patch("importlib.metadata.version", return_value="8.0.1"):
                cls_sbom = sec.build_sbom(REPO_ROOT, exclude_build_tools=True)
        cls_names = {c["name"].lower() for c in cls_sbom["components"]}
        self.assertEqual(cls_names, {"numpy", "scikit-learn", "scipy", "psutil"})

    def test_release_tag_signature_preflight_policy(self) -> None:
        mod = _load_script("scripts/release/verify_release_tag_signature.py", "amde_tag_sig_check")

        unsigned_ref = {"object": {"type": "tag", "sha": "9367cfd26410fdaa7f1051913028d916d6c68b5c"}}
        unsigned_tag = {
            "object": {"sha": "54f9a8f179ff0e9c9b4ef3eb9e9723782696eeed"},
            "verification": {"verified": False, "reason": "unsigned"},
        }
        rep_allow, rc_allow = mod.evaluate_github_tag_payload("v8.0.1", unsigned_ref, unsigned_tag, require_signed_tag=False)
        self.assertEqual(rc_allow, 0)
        self.assertEqual(rep_allow["status"], "UNSIGNED_ALLOWED")
        self.assertFalse(rep_allow["verified"])

        rep_deny, rc_deny = mod.evaluate_github_tag_payload("v8.1.0", unsigned_ref, unsigned_tag, require_signed_tag=True)
        self.assertEqual(rc_deny, 1)
        self.assertEqual(rep_deny["status"], "UNSIGNED_REJECTED")

        signed_tag = {
            "object": {"sha": "54f9a8f179ff0e9c9b4ef3eb9e9723782696eeed"},
            "verification": {"verified": True, "reason": "valid"},
        }
        rep_ok, rc_ok = mod.evaluate_github_tag_payload("v8.1.0", unsigned_ref, signed_tag, require_signed_tag=True)
        self.assertEqual(rc_ok, 0)
        self.assertEqual(rep_ok["status"], "SIGNED_VERIFIED")
        self.assertTrue(rep_ok["verified"])

        lightweight_ref = {"object": {"type": "commit", "sha": "54f9a8f179ff0e9c9b4ef3eb9e9723782696eeed"}}
        rep_lw, rc_lw = mod.evaluate_github_tag_payload("v8.1.0", lightweight_ref, None, require_signed_tag=True)
        self.assertEqual(rc_lw, 1)
        self.assertEqual(rep_lw["status"], "LIGHTWEIGHT_TAG_UNSIGNED")

        bad_sig_tag = {
            "object": {"sha": "54f9a8f179ff0e9c9b4ef3eb9e9723782696eeed"},
            "verification": {"verified": False, "reason": "bad_signature"},
        }
        rep_bad, rc_bad = mod.evaluate_github_tag_payload("v8.1.0", unsigned_ref, bad_sig_tag, require_signed_tag=True)
        self.assertEqual(rc_bad, 1)
        self.assertEqual(rep_bad["status"], "INVALID_SIGNATURE")

        with tempfile.TemporaryDirectory() as td:
            fx = Path(td) / "tag_fx.json"
            fx.write_text(json.dumps({"ref": unsigned_ref, "tag": unsigned_tag}), encoding="utf-8")
            self.assertEqual(mod.main(["--tag", "v8.1.0", "--github-api-json", str(fx), "--require-signed-tag"]), 1)
            self.assertEqual(mod.main(["--tag", "v8.0.1", "--github-api-json", str(fx)]), 0)


if __name__ == "__main__":
    unittest.main()
