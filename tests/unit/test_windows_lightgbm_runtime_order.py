"""Windows regression coverage for LightGBM/scikit-learn OpenMP load order."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import unittest


@unittest.skipUnless(sys.platform == "win32", "Windows DLL load-order regression")
class WindowsLightGBMRuntimeOrderTests(unittest.TestCase):
    def _run_fresh_python(self, program: str) -> subprocess.CompletedProcess[str]:
        repo_root = Path(__file__).resolve().parents[2]
        env = os.environ.copy()
        source_path = str(repo_root / "src")
        prior_pythonpath = env.get("PYTHONPATH")
        env["PYTHONPATH"] = (
            source_path if not prior_pythonpath else source_path + os.pathsep + prior_pythonpath
        )
        return subprocess.run(
            [sys.executable, "-c", program],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    def test_amde_import_preloads_lightgbm_before_sklearn_native_fit(self) -> None:
        program = """
import sys
import amde.wrapper
assert 'lightgbm' in sys.modules, 'AMDE did not preload LightGBM before sklearn'
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from amde.evaluation.pipeline import _get_lgbm_classifier
X = np.random.default_rng(2).normal(size=(40, 8))
y = np.arange(40) % 2
HistGradientBoostingClassifier(max_iter=4).fit(X, y)
_get_lgbm_classifier()(n_estimators=5, n_jobs=1, verbosity=-1).fit(X, y)
print('ORDERED_NATIVE_FITS_OK')
"""
        result = self._run_fresh_python(program)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ORDERED_NATIVE_FITS_OK", result.stdout)

    def test_sklearn_first_reports_unsafe_lightgbm_order_without_calling_native_api(self) -> None:
        program = """
from sklearn.exceptions import NotFittedError
from sklearn.feature_selection import f_classif
from amde.evaluation.pipeline import _get_lgbm_classifier
from amde.core.errors import EvaluationError
import sys
try:
    _get_lgbm_classifier()
except EvaluationError as exc:
    message = str(exc)
    assert 'vcomp140.dll' in message and 'import AMDE before scikit-learn' in message, message
    assert 'lightgbm' not in sys.modules, 'unsafe LightGBM DLL was imported'
    print('UNSAFE_ORDER_REPORTED')
else:
    raise AssertionError('unsafe Windows native load order was not detected')
"""
        result = self._run_fresh_python(program)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("UNSAFE_ORDER_REPORTED", result.stdout)

    def test_lightgbm_preimport_after_sklearn_runtime_fails_closed(self) -> None:
        program = """
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
X = np.random.default_rng(3).normal(size=(40, 8))
y = np.arange(40) % 2
HistGradientBoostingClassifier(max_iter=4).fit(X, y)
import lightgbm
import sys
assert 'lightgbm' in sys.modules
from amde.evaluation.pipeline import _get_lgbm_classifier
from amde.core.errors import EvaluationError
try:
    _get_lgbm_classifier()
except EvaluationError as exc:
    message = str(exc)
    assert 'cannot verify a safe OpenMP DLL load order' in message, message
    assert 'import AMDE before scikit-learn' in message, message
    print('PREIMPORTED_LIGHTGBM_UNSAFE_ORDER_REJECTED')
else:
    raise AssertionError('AMDE allowed LightGBM after sklearn OpenMP was loaded')
"""
        result = self._run_fresh_python(program)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PREIMPORTED_LIGHTGBM_UNSAFE_ORDER_REJECTED", result.stdout)
