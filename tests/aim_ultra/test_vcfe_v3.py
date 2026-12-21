"""VCFE v3 dev-only verification tests (Phase D — zero blind holdout accessed)."""
from __future__ import annotations

import pytest

from amde.aim_ultra.contracts import HoldoutAccessError
from amde.aim_ultra.vcfe.benchmark import DEV_FAMILIES as V1_DEV, HOLDOUT_FAMILIES as V1_HO
from amde.aim_ultra.vcfe_v2.benchmark import DEV_FAMILIES_V2, HOLDOUT_FAMILIES_V2
from amde.aim_ultra.vcfe_v3 import (
    BlindCaseHandleV3,
    DEV_MECHANISMS_V3,
    build_vcfe_suite_v3,
    evaluate_vcfe_v3_dev,
    run_vcfe_v3_method,
    validate_suite_v3_dev,
)


def test_vcfe_v3_disjoint_from_v1_v2_and_blocks_holdout() -> None:
    s3 = set(DEV_MECHANISMS_V3)
    assert s3.isdisjoint(V1_DEV)
    assert s3.isdisjoint(V1_HO)
    assert s3.isdisjoint(DEV_FAMILIES_V2)
    assert s3.isdisjoint(HOLDOUT_FAMILIES_V2)
    with pytest.raises(HoldoutAccessError, match="DRAFT"):
        build_vcfe_suite_v3(split="holdout")


def test_vcfe_v3_dev_suite_validates_and_oracle_scores_1_0() -> None:
    cases = build_vcfe_suite_v3(split="dev", seed=3001)
    meta = validate_suite_v3_dev(cases)
    assert meta["n_cases"] == 84
    assert meta["n_families"] == 6
    assert meta["split"] == "DEV_EXPLORATORY_ONLY"

    res = evaluate_vcfe_v3_dev(cases, ["oracle_upper_bound"])
    o = res["methods"]["oracle_upper_bound"]
    assert o["eca"] == 1.0
    assert o["multi_exact"] == 1.0
    assert o["abst_f1"] == 1.0
    assert o["false_conf"] == 0.0
    assert o["unnecessary_post_y2_probes"] == 0


def test_vcfe_v3_posterior_free_rules_and_immediate_stop_zero_post_y2() -> None:
    cases = build_vcfe_suite_v3(split="dev", seed=3001)[:28]
    # Posterior-free baselines must declare posterior_used=False and hypothesis_probs=None.
    c_pf = run_vcfe_v3_method("posterior_free_dynamic_rules", BlindCaseHandleV3(cases[0]))
    assert c_pf.posterior_used is False
    assert c_pf.hypothesis_probs is None
    assert c_pf.split_tag == "DEV_EXPLORATORY_ONLY"

    # Immediate stop policies eliminate unnecessary post-y2 confirmation probes!
    res = evaluate_vcfe_v3_dev(
        cases,
        [
            "posterior_free_static_rules",
            "posterior_free_dynamic_rules",
            "dynamic_rule_probes",
            "vcfe_v2_gde_eig_frozen",
            "vcfe_v3_vod_lookahead",
            "vcfe_v3_ec2",
        ],
    )
    assert res["methods"]["vcfe_v3_vod_lookahead"]["unnecessary_post_y2_probes"] == 0
    assert res["methods"]["vcfe_v3_ec2"]["unnecessary_post_y2_probes"] == 0
    assert res["methods"]["posterior_free_dynamic_rules"]["unnecessary_post_y2_probes"] == 0
    assert res["methods"]["dynamic_rule_probes"]["unnecessary_post_y2_probes"] == 0


def test_vcfe_v3_determinism_on_dev_case() -> None:
    case = build_vcfe_suite_v3(split="dev", seed=3001)[0]
    c1 = run_vcfe_v3_method("vcfe_v3_vod_lookahead", BlindCaseHandleV3(case))
    c2 = run_vcfe_v3_method("vcfe_v3_vod_lookahead", BlindCaseHandleV3(case))
    assert c1.predicted_causes == c2.predicted_causes
    assert [p.action for p in c1.probes] == [p.action for p in c2.probes]
    assert c1.hypothesis_probs == c2.hypothesis_probs
