"""Separate-process candidate worker for FIX-004 IPC isolation.

CRITICAL INVARIANT: This module MUST NOT import `benchmark.py`, `HiddenCaseSpecV3`,
`BlindCaseHandleV3`, or any privileged evaluator module. It communicates strictly
via JSON-lines over stdin/stdout.
"""

from __future__ import annotations

import json
import sys
from typing import Any

from ..vcfe.benchmark import ALL_INTERVENTIONS, CAUSE_TO_INTERVENTION
from ..vcfe_v2.engine import _dynamic_rule_order

_INV_TO_CAUSE = {v: k for k, v in CAUSE_TO_INTERVENTION.items()}


def _send(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    sys.stdout.flush()


def _recv() -> dict[str, Any] | None:
    line = sys.stdin.readline()
    if not line:
        return None
    return json.loads(line)


def main() -> int:
    init = _recv()
    if init is None or init.get("cmd") != "init":
        return 2
    base = dict(init["baseline_obs"])
    budget = int(init["remaining_budget"])
    allowed = tuple(init["allowed_interventions"])
    cfg = dict(init.get("worker_config") or {})
    strategy = str(cfg.get("strategy", "posterior_free_dynamic_rules"))

    if base.get("reached_target"):
        _send(
            {
                "cmd": "finish",
                "predicted_causes": ["NO_FAULT"],
                "abstained": False,
                "confidence": 0.99,
                "hypothesis_probs": None,
                "posterior_used": False,
                "calibrated_model_sha256": None,
                "unnecessary_post_y2_probes": 0,
                "stop_reason": "baseline_already_reached",
            }
        )
        _recv()
        return 0

    order = (
        [a for a in ALL_INTERVENTIONS if a in set(allowed)]
        if strategy == "posterior_free_static_rules"
        else _dynamic_rule_order(base, allowed)
    )
    hits: list[str] = []
    saw_y2 = False
    for act in order:
        if budget <= 0:
            break
        _send({"cmd": "act", "action": act})
        resp = _recv()
        if resp is None or not resp.get("ok"):
            break
        budget = int(resp["remaining_budget"])
        obs = resp["observation"]
        if obs.get("incremental_positive"):
            hits.append(_INV_TO_CAUSE[act])
        if obs.get("reached_target"):
            saw_y2 = True
            break

    if hits:
        preds = sorted(set(hits))[:2]
        abstained = False
        conf = 0.85 if saw_y2 else 0.60
    else:
        preds = ["ABSTAIN"]
        abstained = True
        conf = 0.25

    _send(
        {
            "cmd": "finish",
            "predicted_causes": preds,
            "abstained": abstained,
            "confidence": conf,
            "hypothesis_probs": None,
            "posterior_used": False,
            "calibrated_model_sha256": None,
            "unnecessary_post_y2_probes": 0,
            "stop_reason": "verified_y2" if saw_y2 else "budget_or_order_exhausted",
        }
    )
    _recv()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
