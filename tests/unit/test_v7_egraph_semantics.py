"""Regression tests for semantics-preserving V7 E-Graph canonicalization."""

from __future__ import annotations

import unittest

import numpy as np

from amde.v6.egraph import EGraph, MAX_ECLASSES, MAX_EGRAPH_ITERS, canonicalize_ir_node
from amde.v6.ir import (
    CandidateDivergenceError,
    IRNode,
    IRType,
    const_node,
    eval_ir_node,
    make_op_node,
    var_node,
)


class V7EGraphSemanticRegressionTests(unittest.TestCase):
    def test_small_nonzero_and_near_one_constants_are_not_rewritten_as_identities(self) -> None:
        g = var_node("g")
        for op, value in (("add", 1e-13), ("mul", 1.0 + 1e-13)):
            with self.subTest(op=op, value=value):
                expr = make_op_node(op, [g, const_node(value)])
                canon = canonicalize_ir_node(expr)
                self.assertEqual(canon.op, op)
                literal = next(arg for arg in canon.args if arg.op == "const")
                self.assertEqual(literal.value, value)

    def test_float_sensitive_rewrites_preserve_runtime_results(self) -> None:
        x = var_node("x")
        b = var_node("t")
        cases = (
            (
                make_op_node("add", (make_op_node("add", (x, b)), make_op_node("neg", (b,)))),
                {"x": 1e-5, "t": 1e12},
            ),
            (make_op_node("lerp", (x, x, var_node("lr"))), {"x": 0.1, "lr": 0.3}),
            (
                make_op_node("sqrt_abs", (make_op_node("square", (x,)),)),
                {"x": 2e6},
            ),
        )

        for expr, env in cases:
            with self.subTest(expr=expr.canonical_json(), env=env):
                expected = eval_ir_node(expr, env)
                canonical = canonicalize_ir_node(expr)
                actual = eval_ir_node(canonical, env)
                self.assertEqual(actual, expected)

    def test_signed_zero_and_ieee_edge_operations_are_preserved(self) -> None:
        positive_zero = const_node(0.0)
        negative_zero = const_node(-0.0)
        self.assertFalse(np.signbit(eval_ir_node(positive_zero, {})))
        self.assertTrue(np.signbit(eval_ir_node(negative_zero, {})))
        self.assertNotEqual(positive_zero.canonical_json(), negative_zero.canonical_json())
        self.assertNotEqual(positive_zero, negative_zero)

        x = var_node("g")
        y = var_node("m")
        expressions = (
            make_op_node("add", (x, positive_zero)),
            make_op_node("mul", (x, positive_zero)),
            make_op_node("sub", (positive_zero, x)),
            make_op_node("sub", (x, negative_zero)),
            make_op_node("sub", (x, x)),
            make_op_node("lerp", (x, y, positive_zero)),
        )
        for expr in expressions:
            with self.subTest(expr=expr.canonical_json()):
                self.assertEqual(canonicalize_ir_node(expr).op, expr.op)

        neg_zero_vec = np.array([-0.0], dtype=np.float64)
        add_expr = expressions[0]
        add_actual = eval_ir_node(canonicalize_ir_node(add_expr), {"g": neg_zero_vec})
        self.assertFalse(bool(np.signbit(add_actual[0])))
        mul_expr = expressions[1]
        mul_actual = eval_ir_node(canonicalize_ir_node(mul_expr), {"g": neg_zero_vec})
        self.assertTrue(bool(np.signbit(mul_actual[0])))

        scalar = var_node("lr")
        sub_zero = make_op_node("sub", (positive_zero, scalar))
        sub_actual = eval_ir_node(canonicalize_ir_node(sub_zero), {"lr": 0.0})
        self.assertFalse(bool(np.signbit(sub_actual)))
        sub_negative_zero = make_op_node("sub", (scalar, negative_zero))
        sub_negative_actual = eval_ir_node(
            canonicalize_ir_node(sub_negative_zero), {"lr": -0.0}
        )
        self.assertFalse(bool(np.signbit(sub_negative_actual)))

    def test_overflow_and_infinity_do_not_collapse_to_finite_identities(self) -> None:
        x = var_node("g")
        y = var_node("m")
        expressions = (
            make_op_node("mul", (x, const_node(0.0))),
            make_op_node("sub", (x, x)),
            make_op_node("add", (x, make_op_node("neg", (x,)))),
            make_op_node("lerp", (x, y, const_node(0.0))),
        )
        env = {"g": np.array([np.inf]), "m": np.array([1.0])}
        for expr in expressions:
            with self.subTest(expr=expr.canonical_json()):
                canonical = canonicalize_ir_node(expr)
                self.assertEqual(canonical.op, expr.op)
                with np.errstate(invalid="ignore"):
                    with self.assertRaises(CandidateDivergenceError):
                        eval_ir_node(canonical, env)

    def test_public_saturation_limits_are_bounded(self) -> None:
        expr = var_node("g")
        with self.assertRaisesRegex(ValueError, "max_iters"):
            canonicalize_ir_node(expr, max_iters=MAX_EGRAPH_ITERS + 1)
        with self.assertRaisesRegex(ValueError, "max_eclasses"):
            canonicalize_ir_node(expr, max_eclasses=MAX_ECLASSES + 1)
        with self.assertRaisesRegex(ValueError, "max_iters"):
            canonicalize_ir_node(expr, max_iters=True)
        with self.assertRaisesRegex(ValueError, "max_eclasses"):
            EGraph(max_eclasses=MAX_ECLASSES + 1)

    def test_deep_and_malformed_nodes_fail_before_saturation(self) -> None:
        expr = var_node("g")
        for _ in range(12):
            expr = IRNode(op="neg", ir_type=IRType.VEC, args=(expr,))
        with self.assertRaisesRegex(ValueError, "depth"):
            canonicalize_ir_node(expr)

        malformed = IRNode(op="neg", ir_type=IRType.VEC, args=())
        with self.assertRaises(ValueError):
            canonicalize_ir_node(malformed)


if __name__ == "__main__":
    unittest.main()
