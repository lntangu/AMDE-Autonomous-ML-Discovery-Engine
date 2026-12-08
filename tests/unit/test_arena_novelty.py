"""Four-layer novelty screening and strict Layer 4 human-review gating tests."""

from __future__ import annotations

import unittest

from amde.arena.novelty.classification import assess_algorithm_novelty
from amde.arena.novelty.prior_art import build_default_prior_art_registry
from amde.arena.novelty.review import HumanReviewRecord
from amde.arena.novelty.semantic_fingerprints import compute_behavioral_fingerprint
from amde.arena.protocol import ChampionshipVerdict, NoveltyClass
from amde.arena.statistics.report import determine_championship_verdict
from amde.v6.ir import AlgIRProgram, const_node, make_baseline_programs, make_op_node, var_node


class ArenaNoveltyScreeningTests(unittest.TestCase):
    def test_known_baseline_classified_as_rediscovery(self) -> None:
        adam = make_baseline_programs()["adam"]
        res = assess_algorithm_novelty(
            algorithm_id="dup_adam",
            program=adam,
            independent_runner_verified=True,
        )
        self.assertEqual(res.novelty_class, NoveltyClass.REDISCOVERY)
        self.assertEqual(res.nearest_match.reference_id, "adam")

    def test_constant_tweak_classified_as_parameter_variant(self) -> None:
        momentum_tweak = AlgIRProgram(
            m_expr=make_op_node("add", [make_op_node("mul", [const_node(0.5), var_node("m")]), var_node("g")]),
            v_expr=const_node(0.0),
            delta_expr=var_node("m"),
            name="momentum_beta_tweak",
        )
        res = assess_algorithm_novelty(
            algorithm_id="tweak_momentum_beta",
            program=momentum_tweak,
            independent_runner_verified=True,
        )
        self.assertEqual(res.novelty_class, NoveltyClass.PARAMETER_VARIANT)
        self.assertEqual(res.nearest_match.reference_id, "momentum")

    def test_never_auto_certifies_independently_validated_novel_without_human_signoff(self) -> None:
        # Distinct safe equation that differs structurally & behaviorally from all prior art
        custom_prog = AlgIRProgram(
            m_expr=make_op_node(
                "lerp",
                [var_node("m"), make_op_node("exp_neg", [make_op_node("abs", [var_node("g")])]), const_node(0.08)],
            ),
            v_expr=make_op_node(
                "add",
                [
                    make_op_node("mul", [var_node("v"), const_node(0.95)]),
                    make_op_node("log1p_abs", [var_node("g")]),
                ],
            ),
            delta_expr=make_op_node(
                "softsign",
                [
                    make_op_node(
                        "mul",
                        [
                            var_node("g"),
                            make_op_node("clip_unit", [make_op_node("add", [var_node("m"), const_node(0.2)])]),
                        ],
                    )
                ],
            ),
            name="distinct_softsign_exp_gate",
        )

        # Even with independent_runner_verified=True, without human signoff it cannot be INDEPENDENTLY_VALIDATED_NOVEL
        no_review = assess_algorithm_novelty(
            algorithm_id="custom_unreviewed",
            program=custom_prog,
            independent_runner_verified=True,
            human_review=None,
        )
        self.assertNotEqual(no_review.novelty_class, NoveltyClass.INDEPENDENTLY_VALIDATED_NOVEL)

        # Invalid short SHA or non-approved decision must still block INDEPENDENTLY_VALIDATED_NOVEL
        bad_review = HumanReviewRecord(
            reviewer="Dr. Reviewer",
            decision="pending",
            reviewed_utc="2026-12-08T00:00:00Z",
            independent_replication_sha256="short",
        )
        still_blocked = assess_algorithm_novelty(
            algorithm_id="custom_pending",
            program=custom_prog,
            independent_runner_verified=True,
            human_review=bad_review,
        )
        self.assertNotEqual(still_blocked.novelty_class, NoveltyClass.INDEPENDENTLY_VALIDATED_NOVEL)

        # Only when independent_runner_verified=True AND valid signed HumanReviewRecord is provided
        if no_review.novelty_class == NoveltyClass.CANDIDATE_NOVEL:
            valid_review = HumanReviewRecord(
                reviewer="Dr. Independent Referee",
                decision="approved_novel",
                reviewed_utc="2026-12-08T12:00:00Z",
                independent_replication_sha256="a" * 64,
            )
            # Deterministic repeat + multi-seed + same-host subprocess WITHOUT independent_runner_verified must still block!
            not_runner_verified = assess_algorithm_novelty(
                algorithm_id="custom_same_host_only",
                program=custom_prog,
                deterministic_repeat_verified=True,
                multi_seed_reproduced=True,
                subprocess_reproduction_attempted=True,
                independent_process_reproduced=True,
                independent_runner_verified=False,
                human_review=valid_review,
            )
            self.assertFalse(not_runner_verified.independent_replication_verified)
            self.assertFalse(not_runner_verified.independent_runner_verified)
            self.assertNotEqual(not_runner_verified.novelty_class, NoveltyClass.INDEPENDENTLY_VALIDATED_NOVEL)

            approved = assess_algorithm_novelty(
                algorithm_id="custom_approved",
                program=custom_prog,
                deterministic_repeat_verified=True,
                multi_seed_reproduced=True,
                subprocess_reproduction_attempted=True,
                independent_process_reproduced=True,
                independent_runner_verified=True,
                human_review=valid_review,
            )
            self.assertTrue(approved.independent_replication_verified)
            self.assertEqual(approved.novelty_class, NoveltyClass.INDEPENDENTLY_VALIDATED_NOVEL)

    def test_prior_art_registry_coverage_and_state_fingerprint(self) -> None:
        reg = build_default_prior_art_registry()
        ref_ids = {e.reference_id for e in reg.entries()}
        self.assertGreaterEqual(len(ref_ids), 12)
        self.assertIn("adafactor_rms_ref", ref_ids)
        adam = make_baseline_programs()["adam"]
        fp = compute_behavioral_fingerprint(adam)
        self.assertTrue(fp.valid)
        # 3 trajectories * 4 steps * (8 delta dims + 2 state signatures) = 120 floats
        self.assertEqual(len(fp.delta_vector), 120)

    def test_championship_verdict_distinguishes_winner_tie_and_incomplete(self) -> None:
        ranking_incomplete = [
            {"entrant_id": "a", "mean_rank": 1.0, "completion_rate": 1.0},
        ]
        v_inc = determine_championship_verdict([], ranking_incomplete, n_seeds=5)
        self.assertEqual(v_inc["verdict"], ChampionshipVerdict.INCOMPLETE.value)

        ranking_win = [
            {"entrant_id": "a", "mean_rank": 1.0, "completion_rate": 1.0},
            {"entrant_id": "b", "mean_rank": 2.0, "completion_rate": 1.0},
        ]
        win_records = []
        for idx in range(8):
            win_records.append({"entrant_id": "a", "task_id": f"t{idx}", "status": "ok", "score": 0.90 + 0.01 * idx})
            win_records.append({"entrant_id": "b", "task_id": f"t{idx}", "status": "ok", "score": 0.70 + 0.01 * idx})
        v_win = determine_championship_verdict(win_records, ranking_win, n_seeds=5)
        self.assertEqual(v_win["verdict"], ChampionshipVerdict.VERIFIED_WINNER.value)

        tie_records = []
        for idx in range(6):
            tie_records.append({"entrant_id": "a", "task_id": f"t{idx}", "status": "ok", "score": 0.80})
            tie_records.append({"entrant_id": "b", "task_id": f"t{idx}", "status": "ok", "score": 0.80})
        v_tie = determine_championship_verdict(
            tie_records,
            [
                {"entrant_id": "a", "mean_rank": 1.5, "completion_rate": 1.0},
                {"entrant_id": "b", "mean_rank": 1.5, "completion_rate": 1.0},
            ],
            n_seeds=5,
        )
        self.assertEqual(v_tie["verdict"], ChampionshipVerdict.VERIFIED_TIE.value)

    def test_fresh_referee_ood_tasks_are_deterministic_per_seed_and_multi_seed(self) -> None:
        from amde.arena.championships.novelty import build_fresh_referee_ood_tasks
        from amde.arena.protocol import ReplicationStatus

        t_a = build_fresh_referee_ood_tasks(seed=11, suite="full_v6")
        t_a2 = build_fresh_referee_ood_tasks(seed=11, suite="full_v6")
        t_b = build_fresh_referee_ood_tasks(seed=23, suite="full_v6")
        self.assertEqual(len(t_a), 8)
        self.assertEqual([t.task_id for t in t_a], [t.task_id for t in t_a2])
        self.assertEqual([t.task_id for t in t_a], [t.task_id for t in t_b])
        self.assertEqual(len(ReplicationStatus), 5)

    def test_novelty_replication_semantics_rejects_conflation(self) -> None:
        from amde.arena.championships.novelty import _validate_independent_runner_attestation

        adam = make_baseline_programs()["adam"]
        # Passing independent_replication_verified=True without independent_runner_verified=True must fail
        with self.assertRaises(ValueError):
            assess_algorithm_novelty(
                algorithm_id="illegal_flag_conflation",
                program=adam,
                deterministic_repeat_verified=True,
                multi_seed_reproduced=True,
                independent_process_reproduced=True,
                independent_runner_verified=False,
                independent_replication_verified=True,
            )

        # Missing subprocess & independent runner evidence must remain False
        no_runner = assess_algorithm_novelty(
            algorithm_id="same_host_multi_seed_only",
            program=adam,
            deterministic_repeat_verified=True,
            multi_seed_reproduced=True,
            subprocess_reproduction_attempted=False,
            independent_process_reproduced=False,
            independent_runner_verified=False,
        )
        self.assertTrue(no_runner.deterministic_repeat_verified)
        self.assertTrue(no_runner.multi_seed_reproduced)
        self.assertFalse(no_runner.subprocess_reproduction_attempted)
        self.assertFalse(no_runner.independent_process_reproduced)
        self.assertFalse(no_runner.independent_runner_verified)
        self.assertFalse(no_runner.independent_replication_verified)

        # Incomplete or mismatched independent-runner attestation must be rejected
        h_adam = adam.structural_hash()
        self.assertFalse(_validate_independent_runner_attestation(None, h_adam))
        self.assertFalse(_validate_independent_runner_attestation({"verified": True}, h_adam))
        self.assertFalse(
            _validate_independent_runner_attestation(
                {
                    "verified": True,
                    "runner_id": "ext-runner-1",
                    "host_fingerprint": "fp-123",
                    "artifact_structural_hash": "wrong",
                    "reproduced_fitness": 0.9,
                },
                h_adam,
            )
        )
        self.assertTrue(
            _validate_independent_runner_attestation(
                {
                    "verified": True,
                    "runner_id": "ext-runner-1",
                    "host_fingerprint": "fp-123",
                    "artifact_structural_hash": h_adam,
                    "reproduced_fitness": 0.9,
                },
                h_adam,
            )
        )


if __name__ == "__main__":
    unittest.main()
