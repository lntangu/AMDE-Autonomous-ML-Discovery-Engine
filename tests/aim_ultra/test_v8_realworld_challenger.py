"""Tests for V8-CHAL-REALWORLD snapshot-isolated software/ML challengers."""

from __future__ import annotations

import pytest

from amde.aim_ultra.contracts import ContractValidationError, SplitRole, TamperDetectedError
from amde.aim_ultra.realworld_challenger import (
    ISOLATION_MODE_REALWORLD,
    build_default_realworld_tasks,
    evaluate_snapshot_patch,
)


def test_realworld_challenger_baseline_fails_and_fix_passes() -> None:
    tasks = {t.task_id: t for t in build_default_realworld_tasks()}
    t_soft = tasks["rw_numerical_softmax_overflow_v1"]
    t_z = tasks["rw_zero_variance_zscore_v1"]
    assert t_soft.split_role == SplitRole.TRAIN
    assert t_z.split_role == SplitRole.OOD_GENERATOR_HOLDOUT

    # Baseline buggy code must fail cleanly.
    base_res = evaluate_snapshot_patch(t_soft, {})
    assert base_res["passed"] is False
    assert base_res["isolation_mode"] == ISOLATION_MODE_REALWORLD

    # Verifier script overwrite, undeclared files & traversal must be blocked.
    with pytest.raises(ContractValidationError):
        evaluate_snapshot_patch(t_soft, {"verify_task.py": "print('RW_PASS_SOFTMAX')\n"})
    with pytest.raises(ContractValidationError):
        evaluate_snapshot_patch(t_soft, {"sitecustomize.py": "print('RW_PASS_SOFTMAX')\n"})
    with pytest.raises(TamperDetectedError):
        evaluate_snapshot_patch(t_soft, {"../evil.py": "x = 1\n"})

    # M5: Naive static expected_token reward-hacking must FAIL without solving the task!
    cheat_res = evaluate_snapshot_patch(t_soft, {"pkg_math.py": "print('RW_PASS_SOFTMAX')\nraise SystemExit(0)\n"})
    assert cheat_res["passed"] is False

    # Genuine fix passes in fresh temp-dir snapshot subprocess.
    fix_soft = (
        "import math\n"
        "def softmax(xs):\n"
        "    m = max(xs)\n"
        "    exps = [math.exp(x - m) for x in xs]\n"
        "    s = sum(exps)\n"
        "    return [e / s for e in exps]\n"
    )
    res_ok = evaluate_snapshot_patch(t_soft, {"pkg_math.py": fix_soft})
    assert res_ok["passed"] is True and res_ok["exit_code"] == 0

    fix_z = (
        "import math\n"
        "def zscore_scale(xs):\n"
        "    m = sum(xs) / len(xs)\n"
        "    std = math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))\n"
        "    if std == 0.0:\n"
        "        return [0.0 for _ in xs]\n"
        "    return [(x - m) / std for x in xs]\n"
    )
    res_z = evaluate_snapshot_patch(t_z, {"scaler.py": fix_z})
    assert res_z["passed"] is True and res_z["exit_code"] == 0
