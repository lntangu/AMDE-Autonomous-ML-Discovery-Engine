"""Four-layer novelty screening and strict Layer 4 human-review gating tests."""

from __future__ import annotations

import unittest

from amde.arena.novelty.classification import assess_algorithm_novelty
from amde.arena.novelty.review import HumanReviewRecord
from amde.arena.protocol import NoveltyClass
from amde.v6.ir import AlgIRProgram, const_node, make_baseline_programs, make_op_node, var_node


class ArenaNoveltyScreeningTests(unittest.TestCase):
    def test_known_baseline_classified_as_rediscovery(self) -> None:
        adam = make_baseline_programs()["adam"]
        res = assess_algorithm_novelty(
            algorithm_id="dup_adam",
            program=adam,
            independent_replication_verified=True,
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
            independent_replication_verified=True,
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

        # Even with replication=True, without human signoff it cannot be INDEPENDENTLY_VALIDATED_NOVEL
        no_review = assess_algorithm_novelty(
            algorithm_id="custom_unreviewed",
            program=custom_prog,
            independent_replication_verified=True,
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
            independent_replication_verified=True,
            human_review=bad_review,
        )
        self.assertNotEqual(still_blocked.novelty_class, NoveltyClass.INDEPENDENTLY_VALIDATED_NOVEL)

        # Only when replication=True AND valid signed HumanReviewRecord is provided
        if no_review.novelty_class == NoveltyClass.CANDIDATE_NOVEL:
            valid_review = HumanReviewRecord(
                reviewer="Dr. Independent Referee",
                decision="approved_novel",
                reviewed_utc="2026-12-08T12:00:00Z",
                independent_replication_sha256="a" * 64,
            )
            approved = assess_algorithm_novelty(
                algorithm_id="custom_approved",
                program=custom_prog,
                independent_replication_verified=True,
                human_review=valid_review,
            )
            self.assertEqual(approved.novelty_class, NoveltyClass.INDEPENDENTLY_VALIDATED_NOVEL)


if __name__ == "__main__":
    unittest.main()
