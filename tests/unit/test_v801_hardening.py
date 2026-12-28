"""AMDE V8.0.1 hardening, reproducibility, packaging, profile, adapter, ONNX & SBOM regressions."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _load_script(rel: str, name: str):
    path = REPO_ROOT / rel
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestV801Hardening(unittest.TestCase):
    def test_engine_sealed_holdout_empty_token_raises_evaluation_error(self) -> None:
        import numpy as np
        from amde.core.contracts import Candidate
        from amde.core.errors import EvaluationError
        from amde.engine import AMDE4Engine

        with AMDE4Engine(n_features=4, is_classification=True, seed=42, n_jobs=1) as eng:
            eng.incumbent_candidate = Candidate(
                genome={"preprocessing": {}, "model": {"family": "linear"}},
                canonical_hash="abc123def456",
                generation=0,
                strategy_used="unit_test",
                parent_hashes=(),
            )
            with self.assertRaises(EvaluationError):
                eng.evaluate_sealed_holdout(
                    np.zeros((4, 4)), np.array([0, 1, 0, 1]), None, token=""
                )

    def test_elite_and_pareto_archives_tie_break_by_canonical_hash(self) -> None:
        from amde.archive.elite import EliteArchive
        from amde.archive.pareto import ParetoArchive
        from amde.core.contracts import Candidate

        c_b = Candidate(genome={"model": {"family": "b"}}, canonical_hash="bbbbbbbbbbbb", generation=0, strategy_used="s", parent_hashes=())
        c_a = Candidate(genome={"model": {"family": "a"}}, canonical_hash="aaaaaaaaaaaa", generation=0, strategy_used="s", parent_hashes=())

        e1 = EliteArchive(capacity=1)
        e1.add(c_b, 0.9)
        e1.add(c_a, 0.9)
        e2 = EliteArchive(capacity=1)
        e2.add(c_a, 0.9)
        e2.add(c_b, 0.9)
        self.assertEqual(e1.best_candidate.canonical_hash, "aaaaaaaaaaaa")
        self.assertEqual(e2.best_candidate.canonical_hash, "aaaaaaaaaaaa")

        p1 = ParetoArchive(capacity=2)
        p1.update(c_b, loss=-0.5, latency=10.0, memory=50.0)
        p1.update(c_a, loss=-0.5, latency=10.0, memory=50.0)
        p2 = ParetoArchive(capacity=2)
        p2.update(c_a, loss=-0.5, latency=10.0, memory=50.0)
        p2.update(c_b, loss=-0.5, latency=10.0, memory=50.0)
        # Verify crowding distance tie-break determinism across insertion orders.
        c_c = Candidate(genome={"model": {"family": "c"}}, canonical_hash="cccccccccccc", generation=0, strategy_used="s", parent_hashes=())
        c_d = Candidate(genome={"model": {"family": "d"}}, canonical_hash="dddddddddddd", generation=0, strategy_used="s", parent_hashes=())
        for order in ((c_d, c_c, c_b, c_a), (c_a, c_b, c_c, c_d)):
            pa = ParetoArchive(capacity=3)
            for idx, cand in enumerate(order):
                # Give distinct non-dominated endpoints plus two tied middle points
                if cand is c_a:
                    pa.update(cand, loss=-0.9, latency=20.0, memory=50.0)
                elif cand is c_d:
                    pa.update(cand, loss=-0.1, latency=2.0, memory=50.0)
                else:
                    pa.update(cand, loss=-0.5, latency=11.0, memory=50.0)
            self.assertEqual(len(pa.frontier), 3)
            hashes = sorted(item["candidate_hash"] for item in pa.frontier)
            self.assertEqual(hashes, ["aaaaaaaaaaaa", "bbbbbbbbbbbb", "dddddddddddd"])

    def test_egada_duration_jitter_sensitivity_documented_for_v81(self) -> None:
        """Regression recording why wall-clock time_budget runs can diverge under duration jitter."""
        from amde.controller.egada import EGADAController

        strats = ["random_search", "evolutionary_elitist", "local_refinement", "bayesian_tpe"]

        def trace(d1: float) -> list[str]:
            ctrl = EGADAController(strats)
            rng = random.Random(42)
            out: list[str] = []
            for i in range(12):
                s = ctrl.select_strategy(rng, i / 12.0)
                out.append(s)
                ctrl.update_feedback(
                    s,
                    val_score=0.5 + (0.3 if i == 1 else 0.0),
                    train_duration=d1 if i == 1 else 0.2,
                    is_novel=True,
                    is_duplicate=False,
                    is_failure=False,
                )
            return out

        self.assertEqual(trace(0.10), trace(0.10))
        self.assertNotEqual(trace(0.10), trace(0.12))

    def test_amde4engine_fixed_budget_repeatability_single_and_multi_worker(self) -> None:
        from sklearn.datasets import load_wine
        from sklearn.model_selection import train_test_split
        from amde.engine import AMDE4Engine

        X, y = load_wine(return_X_y=True)
        X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

        for n_jobs in (1, 2):
            runs = []
            for _ in range(2):
                with AMDE4Engine(
                    n_features=X.shape[1],
                    is_classification=True,
                    seed=42,
                    n_jobs=n_jobs,
                    metric="balanced_accuracy",
                ) as eng:
                    res = eng.search(
                        X_tr, y_tr, X_val, y_val,
                        dataset_name="wine_repro",
                        budget=6,
                        timeout_seconds=30.0,
                    )
                    runs.append((
                        res["evaluations_completed"],
                        res["incumbent_candidate"]["canonical_hash"],
                        round(float(res["incumbent_score"]), 8),
                        [t["candidate_hash"] for t in eng.trial_history],
                        [t["strategy"] for t in eng.trial_history],
                    ))
            self.assertEqual(runs[0], runs[1], f"AMDE4Engine diverged for n_jobs={n_jobs}")

    def test_setup_py_optional_build_ext_falls_back_without_compiler(self) -> None:
        import io
        from contextlib import redirect_stdout
        from setuptools import Distribution

        setup_mod = _load_script("setup.py", "amde_setup_mod_v801")
        dist = Distribution({"name": "amde-automl", "version": "8.0.1"})
        cmd = setup_mod.OptionalBuildExt(dist)
        cmd.initialize_options()
        cmd.finalize_options()
        cmd.compiler = None

        buf = io.StringIO()
        with (
            mock.patch.dict("os.environ", {"AMDE_DISABLE_NATIVE_BUILD": "0"}),
            mock.patch("setuptools.command.build_ext.build_ext.run", return_value=None),
            redirect_stdout(buf),
        ):
            cmd.run()
        self.assertIn("Portable C99 shared library skipped", buf.getvalue())

        buf2 = io.StringIO()
        cmd.compiler = object()
        with (
            mock.patch.dict("os.environ", {"AMDE_DISABLE_NATIVE_BUILD": "0"}),
            mock.patch("setuptools.command.build_ext.build_ext.run", return_value=None),
            mock.patch.object(setup_mod, "_build_portable_c_shared_lib", side_effect=RuntimeError("cl.exe not found")),
            redirect_stdout(buf2),
        ):
            cmd.run()
        self.assertIn("cl.exe not found", buf2.getvalue())

    def test_profiles_match_pyproject_extras(self) -> None:
        try:
            import tomllib
        except ModuleNotFoundError:
            import tomli as tomllib  # type: ignore[no-redef]
        from amde_v8.profiles import ALL_PROFILES, PROFILE_SPECS

        pyproj = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        dist_name = pyproj["project"]["name"]
        extras = pyproj["project"]["optional-dependencies"]
        for p in ALL_PROFILES:
            spec = PROFILE_SPECS[p]
            self.assertEqual(spec.distribution_name, dist_name)
            self.assertIn(spec.extra_name, extras)
        self.assertIn("transitively", PROFILE_SPECS["classic"].release_scope_note)

    def test_aim_ultra_ga_adapter_reports_verification_source(self) -> None:
        from amde_v75.adapters.aim_ultra_ga import AimUltraGaAdapter, ENV_GIT_DIR

        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "no_such_git"
            ad = AimUltraGaAdapter(git_dir=missing)
            self.assertEqual(ad.verification_source, "explicit_arg")
            res = ad.verify_ga_anchor()
            self.assertFalse(res.ok)
            self.assertEqual(res.payload.get("verification_source"), "explicit_arg")

            with mock.patch.dict("os.environ", {ENV_GIT_DIR: str(missing)}):
                ad_env = AimUltraGaAdapter()
                self.assertEqual(ad_env.verification_source, "env_override")

    def test_validate_onnx_artifact_safe_reads_single_fd(self) -> None:
        from amde_v8.anmc.runtime import _read_regular_file_nofollow, validate_onnx_artifact_safe

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "dummy.onnx"
            payload = b"onnx-bytes-test"
            p.write_bytes(payload)
            raw, sha = _read_regular_file_nofollow(p)
            self.assertEqual(raw, payload)
            import hashlib
            self.assertEqual(sha, hashlib.sha256(payload).hexdigest())

            fake_onnx = mock.MagicMock()
            fake_model = mock.MagicMock()
            fake_model.opset_import = []
            fake_model.graph.initializer = []
            fake_model.graph.node = []
            fake_onnx.load_model_from_string.return_value = fake_model
            with mock.patch.dict(sys.modules, {"onnx": fake_onnx}):
                out = validate_onnx_artifact_safe(p)
            self.assertTrue(out["graph_checked"])
            self.assertEqual(out["sha256"], sha)
            fake_onnx.load_model_from_string.assert_called_once_with(payload)

    def test_security_audit_sbom_and_live_scanner_gating(self) -> None:
        sec = _load_script("scripts/security_supply_chain_audit.py", "amde_sec_audit_v801")
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            whl = tdir / "demo.whl"
            whl.write_bytes(b"wheel-content")
            sbom = sec.build_sbom(
                REPO_ROOT,
                wheel_path=whl,
                include_cargo_locks=False,
                exclude_build_tools=True,
            )
            self.assertEqual(sbom["bomFormat"], "CycloneDX")
            self.assertEqual(sbom["specVersion"], "1.5")
            self.assertTrue(sbom["metadata"].get("tools"))
            self.assertTrue(sbom["metadata"]["component"].get("hashes"))
            self.assertIn("dependencies", sbom)
            comp_names = {c["name"].lower() for c in sbom["components"]}
            self.assertNotIn("pip-audit", comp_names)
            self.assertNotIn("cyclonedx-python-lib", comp_names)
            self.assertFalse(any(c["purl"].startswith("pkg:cargo/") for c in sbom["components"]))

            pip_vuln = tdir / "pip_audit.json"
            pip_vuln.write_text(
                json.dumps({
                    "dependencies": [
                        {"name": "lightgbm", "version": "4.7.0", "vulns": [{"id": "CVE-2026-92786", "fix_versions": []}]}
                    ]
                }),
                encoding="utf-8",
            )
            rep_out = tdir / "sec_rep.json"
            rc = sec.main([
                "--repo-root", str(REPO_ROOT),
                "--wheel-path", str(whl),
                "--pip-audit-json", str(pip_vuln),
                "--exclude-build-tools",
                "--signing-status", "KEYLESS_SIGSTORE_OIDC_VERIFIED",
                "--report-out", str(rep_out),
            ])
            self.assertEqual(rc, 0)
            rep = json.loads(rep_out.read_text(encoding="utf-8"))
            self.assertEqual(rep["status"], "PASS_WITH_ADVISORIES")
            self.assertEqual(rep["signing_status"], "KEYLESS_SIGSTORE_OIDC_VERIFIED")
            self.assertEqual(len(rep["live_pip_audit_advisories"]), 1)

            rc_strict = sec.main([
                "--repo-root", str(REPO_ROOT),
                "--pip-audit-json", str(pip_vuln),
                "--strict-advisories",
            ])
            self.assertEqual(rc_strict, 1)


if __name__ == "__main__":
    unittest.main()
