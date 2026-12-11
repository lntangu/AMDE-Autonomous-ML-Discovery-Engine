"""Unit and integration tests for AMDE v6 Autonomous Method Discovery foundation."""

from __future__ import annotations

import gc
import importlib.util
import math
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None

from amde.v6 import (
    AlgIRProgram,
    BehavioralMAPElites,
    BehavioralProbe,
    CandidateDivergenceError,
    ControlledMetaDiscovery,
    EGraph,
    IRType,
    IRValidationError,
    MotifLibrary,
    OptimizerState,
    ResearchMemory,
    SE_QDM_Engine,
    SealedOODSuite,
    SearchPolicyGenome,
    build_discovery_tasks,
    build_validation_tasks,
    canonicalize_ir_node,
    canonicalize_program,
    const_node,
    evaluate_program_on_tasks,
    independent_pytorch_mlp_verify,
    make_baseline_programs,
    make_op_node,
    run_adversarial_checks,
    run_sandboxed_task,
    step_program,
    var_node,
    verify_differential_agreement,
)
from amde.v6.benchmarks import run_program_on_single_task
from amde.v6.operators import motif_inject, polish_constants, random_program


class V6FoundationTests(unittest.TestCase):
    """Verifies AlgIR semantics, E-Graph soundness, QD/Motifs, isolation, and differential/PyTorch parity."""

    def test_ir_typing_bounds_and_json_roundtrip(self) -> None:
        g = var_node("g")
        m = var_node("m")
        node = make_op_node("lerp", [g, m, const_node(0.9)])
        self.assertEqual(node.ir_type, IRType.VEC)
        prog = AlgIRProgram(m_expr=node, v_expr=const_node(0.0), delta_expr=m, name="mom_test")
        rt = AlgIRProgram.from_dict(prog.to_dict())
        self.assertEqual(prog.structural_hash(), rt.structural_hash())

        # Type error: reduction requires VEC argument
        with self.assertRaises(IRValidationError):
            make_op_node("rms_norm", [const_node(1.0)])

        # Depth limit error
        cur = g
        for _ in range(10):
            cur = make_op_node("neg", [cur])
        with self.assertRaises(IRValidationError):
            AlgIRProgram(m_expr=cur, v_expr=const_node(0.0), delta_expr=g)

    def test_all_9_native_baselines_match_reference_and_differential_interpreter(self) -> None:
        baselines = make_baseline_programs()
        self.assertEqual(len(baselines), 9)
        rng = np.random.RandomState(77)
        grads = [rng.randn(6) * 0.5 for _ in range(6)]
        x0 = rng.randn(6) * 1.1
        lr = 0.02

        # Verify pure-Python scalar differential agreement (< 1e-5) for every baseline
        for name, prog in baselines.items():
            diff = verify_differential_agreement(prog, dim=6, steps=6, lr=lr, tol=1e-5)
            self.assertTrue(diff["passed"], f"Differential mismatch for {name}: {diff}")

        # Verify numerical equivalence against independent textbook formulas for Adam & Lion
        # (div_pos adds EPS=1e-8 to bias-correction denominator, bounding diff within 1e-6)
        x_ir = x0.copy()
        st = OptimizerState.zeros_like(x_ir)
        x_ref = x0.copy()
        m_ref = np.zeros_like(x0)
        v_ref = np.zeros_like(x0)
        for t, g in enumerate(grads, start=1):
            x_ir, st, _ = step_program(baselines["adam"], st, g, x_ir, lr=lr)
            m_ref = 0.9 * m_ref + 0.1 * g
            v_ref = 0.999 * v_ref + 0.001 * (g * g)
            m_hat = m_ref / (1.0 - (0.9 ** t))
            v_hat = v_ref / (1.0 - (0.999 ** t))
            x_ref = x_ref - lr * (m_hat / (np.sqrt(v_hat + 1e-8)))
        np.testing.assert_allclose(x_ir, x_ref, atol=1e-6, rtol=1e-6)

        # 2. Lion (Chen et al., NeurIPS 2023)
        x_ir = x0.copy()
        st = OptimizerState.zeros_like(x_ir)
        x_ref = x0.copy()
        m_ref = np.zeros_like(x0)
        for g in grads:
            x_ir, st, _ = step_program(baselines["lion"], st, g, x_ir, lr=lr)
            c_ref = 0.9 * m_ref + 0.1 * g
            x_ref = x_ref - lr * np.sign(c_ref)
            m_ref = 0.99 * m_ref + 0.01 * g
        np.testing.assert_allclose(x_ir, x_ref, atol=1e-9, rtol=1e-7)

    def test_egraph_collapses_algebraic_equivalences(self) -> None:
        g = var_node("g")
        m = var_node("m")
        c0 = const_node(0.0)
        c1 = const_node(1.0)

        # Commutativity and double negation remain safe for floating-point values.
        expr1 = make_op_node("add", [make_op_node("neg", [make_op_node("neg", [g])]), m])
        expr2 = make_op_node("add", [m, g])
        self.assertEqual(canonicalize_ir_node(expr1).canonical_json(), canonicalize_ir_node(expr2).canonical_json())

        # Self-subtraction is retained because equal infinities produce NaN.
        sub_self = make_op_node("sub", [m, m])
        self.assertEqual(canonicalize_ir_node(sub_self).canonical_json(), sub_self.canonical_json())

        # add(a, b) == add(b, a)
        a_b = make_op_node("add", [g, m])
        b_a = make_op_node("add", [m, g])
        self.assertEqual(canonicalize_ir_node(a_b).canonical_json(), canonicalize_ir_node(b_a).canonical_json())

        # Preserve lerp(a, a, w): float64 arithmetic can round differently from a.
        lerp_same = make_op_node("lerp", [g, g, const_node(0.75)])
        self.assertEqual(canonicalize_ir_node(lerp_same).canonical_json(), lerp_same.canonical_json())

        # Program canonicalization gives matching hash
        p1 = AlgIRProgram(m_expr=expr1, v_expr=sub_self, delta_expr=a_b)
        p2 = AlgIRProgram(m_expr=expr2, v_expr=sub_self, delta_expr=b_a)
        _, h1 = canonicalize_program(p1)
        _, h2 = canonicalize_program(p2)
        self.assertEqual(h1, h2)

    def test_behavioral_probe_rejects_inert_and_divergent_programs(self) -> None:
        probe = BehavioralProbe(dim=8)
        g = var_node("g")
        inert = AlgIRProgram(m_expr=g, v_expr=const_node(0.0), delta_expr=const_node(0.0))
        pr_inert = probe.probe(inert)
        self.assertFalse(pr_inert.valid)
        self.assertEqual(pr_inert.failure_reason, "InertZeroUpdate")

        adam = make_baseline_programs()["adam"]
        pr_adam = probe.probe(adam)
        self.assertTrue(pr_adam.valid)
        self.assertTrue(all(0.0 <= d <= 1.0 for d in pr_adam.descriptor))
        self.assertEqual(len(pr_adam.behavioral_hash), 64)

    def test_qd_archive_and_wake_sleep_motif_extraction(self) -> None:
        probe = BehavioralProbe(dim=8)
        archive = BehavioralMAPElites()
        baselines = make_baseline_programs()
        for idx, (name, prog) in enumerate(baselines.items()):
            pr = probe.probe(prog)
            self.assertTrue(pr.valid)
            archive.add(
                prog,
                egraph_hash=prog.structural_hash(),
                behavioral_hash=pr.behavioral_hash,
                fitness=0.5 + 0.05 * idx,
                descriptor=pr.descriptor,
                generation=0,
                operator="seed",
            )
        self.assertGreaterEqual(len(archive.niches), 3)
        self.assertGreater(archive.coverage, 0.0)
        self.assertGreater(archive.qd_score, 1.0)

        motifs = MotifLibrary(max_motifs=16)
        count = motifs.sleep_extract(archive.entries(), min_distinct_niches=2)
        self.assertGreater(count, 0)
        injected = motif_inject(baselines["sgd"], motifs, random.Random(42))
        self.assertIsInstance(injected, AlgIRProgram)

    def test_strict_evaluation_budget_accounting_with_polishing(self) -> None:
        tasks = build_discovery_tasks()[:3]
        policy = SearchPolicyGenome(polish_prob=0.6, polish_max_evals=5, sleep_interval=15)
        eng = SE_QDM_Engine(policy=policy, method_label="budget_test")
        res = eng.run(tasks, budget=30, seed=11)
        self.assertLessEqual(res["evals_consumed"], 30)
        self.assertGreater(res["evals_consumed"], 0)
        self.assertGreaterEqual(res["best_fitness"], 0.0)

    def test_sealed_ood_suite_single_use_and_token_gate(self) -> None:
        suite = SealedOODSuite()
        with self.assertRaises(PermissionError):
            suite.open_tasks("wrong_token")
        tasks = suite.open_tasks(suite.token)
        self.assertEqual(len(tasks), 8)
        self.assertTrue(suite.is_opened)
        with self.assertRaises(RuntimeError):
            suite.open_tasks(suite.token)

    def test_subprocess_sandbox_execution_and_timeout(self) -> None:
        adam = make_baseline_programs()["adam"]
        ok_res = run_sandboxed_task(
            {"kind": "eval", "program": adam.to_dict(), "tier": "validation", "fixed_lr": 0.03},
            timeout_s=30.0,
        )
        self.assertEqual(ok_res["status"], "completed")
        self.assertGreater(ok_res["result"]["fitness"], 0.2)

        to_res = run_sandboxed_task({"kind": "sleep_test", "seconds": 3.0}, timeout_s=0.4)
        self.assertEqual(to_res["status"], "timeout")

    def test_adversarial_and_differential_verification(self) -> None:
        adam = make_baseline_programs()["adam"]
        adv = run_adversarial_checks(adam, lr=0.03)
        self.assertTrue(adv["all_passed"], f"Adversarial checks failed: {adv}")

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is optional")
    def test_independent_pytorch_mlp_verification(self) -> None:
        adam = make_baseline_programs()["adam"]
        pt = independent_pytorch_mlp_verify(adam, program_lr=0.03, seeds=(11,))
        self.assertIn("breast_cancer", pt["summary"])
        self.assertIn("wine", pt["summary"])
        self.assertGreater(pt["summary"]["breast_cancer"]["discovered"]["mean_test_acc"], 0.85)
        self.assertGreater(pt["summary"]["wine"]["discovered"]["mean_test_acc"], 0.85)

    def test_controlled_meta_discovery_promotion_and_rollback(self) -> None:
        tasks = build_discovery_tasks()[:2]

        def fake_eval(pol: SearchPolicyGenome, ts, budget: int, seed: int) -> dict[str, object]:
            # Default scores 0.50; higher polish_prob > 0.30 scores 0.70; zero polish scores 0.30 (should rollback)
            score = 0.70 if pol.polish_prob > 0.30 else (0.30 if pol.polish_prob < 0.05 else 0.50)
            return {"best_fitness": score, "per_task": {t.task_id: {"score": score} for t in ts}}

        meta = ControlledMetaDiscovery(fake_eval, inner_budget=10, n_policy_candidates=4, meta_seeds=(1, 2), seed=42)
        bad_pol = SearchPolicyGenome(polish_prob=0.0, polish_max_evals=0)
        res_rb = meta.gate_policy(bad_pol, tasks)
        self.assertFalse(res_rb.promoted)
        self.assertTrue(res_rb.rollback_triggered)
        self.assertEqual(res_rb.status, "REJECTED_ROLLBACK")
        self.assertEqual(res_rb.selected_policy.policy_hash(), SearchPolicyGenome.default().policy_hash())

        good_pol = SearchPolicyGenome(polish_prob=0.45, polish_max_evals=4)
        res_ok = meta.gate_policy(good_pol, tasks)
        self.assertTrue(res_ok.promoted)
        self.assertFalse(res_ok.rollback_triggered)
        self.assertEqual(res_ok.status, "PROMOTED")

    def test_research_memory_persistence_integrity_and_cleanup(self) -> None:
        mem = ResearchMemory()
        temp_path = mem.base_dir
        self.assertTrue(temp_path.exists())
        adam = make_baseline_programs()["adam"]
        mem.record_discovery(
            program_hash=adam.structural_hash(),
            name="adam_ref",
            epistemic_status="VERIFIED",
            discovery_fitness=0.85,
            validation_fitness=0.83,
            ood_fitness=0.80,
            program_dict=adam.to_dict(),
            lineage={"source": "test"},
        )
        rows = mem.get_discoveries(status="VERIFIED")
        self.assertEqual(len(rows), 1)
        valid, msg = mem.verify_integrity()
        self.assertTrue(valid, msg)
        mem.close()
        mem.close()  # idempotent
        self.assertTrue(mem.ledger.is_closed)
        self.assertFalse(mem.ledger.is_worker_alive)
        self.assertFalse(temp_path.exists())

    def test_egraph_preserves_float_grouping_and_constant_folding(self) -> None:
        a = var_node("t")
        b = const_node(2.0)
        c = const_node(3.0)
        folded = canonicalize_ir_node(make_op_node("add", [a, make_op_node("add", [b, c])]))
        direct = canonicalize_ir_node(make_op_node("add", [make_op_node("add", [a, b]), c]))
        self.assertNotEqual(folded.canonical_json(), direct.canonical_json())

        # Pure scalar closed expression collapses completely to single const(5.0)
        pure = canonicalize_ir_node(make_op_node("add", [b, c]))
        self.assertEqual(pure.op, "const")
        self.assertAlmostEqual(float(pure.value or 0.0), 5.0, places=6)

    def test_baseline_search_runners_respect_matched_budget(self) -> None:
        from amde.v6 import (
            run_random_search_baseline,
            run_regularized_evolution_baseline,
            run_standard_gp_baseline,
        )

        tasks = build_discovery_tasks()[:2]
        for fn in (run_random_search_baseline, run_standard_gp_baseline, run_regularized_evolution_baseline):
            res = fn(tasks, budget=15, seed=11)
            self.assertLessEqual(res["evals_consumed"], 15)
            self.assertGreater(res["evals_consumed"], 0)
            self.assertGreaterEqual(res["best_fitness"], 0.0)

    def test_operators_preserve_typing_and_bounds(self) -> None:
        from amde.v6.operators import crossover, egraph_rewrite_mutate, mutate_point, mutate_subtree

        rng = random.Random(123)
        p1 = random_program(rng, name="op1")
        p2 = random_program(rng, name="op2")
        for cand in (
            mutate_subtree(p1, rng),
            mutate_point(p1, rng),
            crossover(p1, p2, rng),
            egraph_rewrite_mutate(p1, rng),
        ):
            self.assertEqual(cand.m_expr.ir_type, IRType.VEC)
            self.assertIsInstance(cand, AlgIRProgram)

    def test_discovery_and_validation_tasks_provenance(self) -> None:
        disc = build_discovery_tasks()
        val = build_validation_tasks()
        self.assertEqual(len(disc), 6)
        self.assertEqual(len(val), 4)
        for t in disc + val:
            self.assertEqual(len(t.provenance_sha256), 64)

    def test_divergence_error_raised_on_nan_or_overflow(self) -> None:
        sgd = make_baseline_programs()["sgd"]
        x = np.ones(4, dtype=np.float64)
        st = OptimizerState.zeros_like(x)
        with self.assertRaises(CandidateDivergenceError):
            step_program(sgd, st, np.array([float("nan"), 1.0, 1.0, 1.0]), x, lr=0.01)

    def test_online_operator_bandit_adapts_weights_with_floor(self) -> None:
        from amde.v6.meta_policy import OnlineOperatorBandit

        b = OnlineOperatorBandit((0.2, 0.2, 0.2, 0.2, 0.2), eta=0.25)
        for _ in range(10):
            b.update("egraph_rewrite", 1.0)
        self.assertAlmostEqual(sum(b.probs), 1.0, places=5)
        self.assertGreater(b.probs[3], b.probs[0])
        self.assertTrue(all(p >= 0.03 - 1e-9 for p in b.probs))

    def test_statistical_ood_audit_outputs_holm_adjusted_pvalues(self) -> None:
        from amde.v6 import statistical_ood_audit

        cand = {f"f{i}": 0.85 for i in range(8)}
        bases = {
            "b1": {f"f{i}": 0.60 for i in range(8)},
            "b2": {f"f{i}": 0.85 for i in range(8)},
        }
        audit = statistical_ood_audit(cand, bases, seed=42)
        self.assertIn("b1", audit)
        self.assertLess(audit["b1"]["holm_adjusted_p"], 0.05)
        self.assertTrue(audit["b1"]["holm_significant"])
        self.assertFalse(audit["b2"]["holm_significant"])

    def test_behavioral_probe_rejects_constant_drift_and_asymmetric_updates(self) -> None:
        probe = BehavioralProbe(dim=8)
        for name, base_prog in make_baseline_programs().items():
            pr_base = probe.probe(base_prog)
            self.assertTrue(pr_base.valid, f"Expected baseline {name} to pass probe, got {pr_base.failure_reason}")

        const_drift = AlgIRProgram(
            m_expr=var_node("g"),
            v_expr=make_op_node("square", (var_node("g"),)),
            delta_expr=const_node(10.0),
            name="const_drift",
        )
        pr_drift = probe.probe(const_drift)
        self.assertFalse(pr_drift.valid)
        self.assertEqual(pr_drift.failure_reason, "NonStationaryAtZeroGrad")

        asym_cheat = AlgIRProgram(
            m_expr=var_node("g"),
            v_expr=make_op_node("abs", (var_node("g"),)),
            delta_expr=make_op_node("div_pos", (var_node("v"), var_node("v"))),
            name="asym_cheat",
        )
        pr_asym = probe.probe(asym_cheat)
        self.assertFalse(pr_asym.valid)
        self.assertEqual(pr_asym.failure_reason, "AsymmetricOrNonDescent")

    def test_gp_and_regevol_consume_full_budget(self) -> None:
        from amde.v6 import (
            SE_QDM_Engine,
            build_discovery_tasks,
            run_regularized_evolution_baseline,
            run_standard_gp_baseline,
        )

        tasks = build_discovery_tasks()[:2]
        gp_res = run_standard_gp_baseline(tasks, budget=30, seed=11)
        re_res = run_regularized_evolution_baseline(tasks, budget=30, seed=11)
        full_res = SE_QDM_Engine(method_label="full_test").run(tasks, budget=30, seed=11)
        self.assertEqual(gp_res["evals_consumed"], 30)
        self.assertEqual(re_res["evals_consumed"], 30)
        self.assertLessEqual(full_res["evals_consumed"], 30)
        self.assertGreaterEqual(len(full_res.get("top_programs", [])), 1)

    def test_egraph_preserves_zero_sensitive_expressions_and_deep_trees(self) -> None:
        g = var_node("g")
        zero_vec = make_op_node("mul", (g, const_node(0.0)))
        rms_zero = make_op_node("rms_norm", (zero_vec,))
        c_rms = canonicalize_ir_node(rms_zero)
        self.assertEqual(c_rms.op, "rms_norm")
        self.assertEqual(c_rms.args[0].op, "mul")

        mean_zero = make_op_node("mean_abs", (make_op_node("sub", (g, g)),))
        c_mean = canonicalize_ir_node(mean_zero)
        self.assertEqual(c_mean.op, "mean_abs")
        self.assertEqual(c_mean.args[0].op, "sub")

        # Depth-6 nested expression with commutative children
        deep = g
        for idx in range(5):
            deep = make_op_node("add", (deep, const_node(float(idx + 1))))
        c_deep = canonicalize_ir_node(deep)
        self.assertLessEqual(c_deep.depth(), 6)

    def test_v6_cli_info_baselines_verify_and_demo(self) -> None:
        import io
        import json
        from contextlib import redirect_stdout
        import amde
        from amde.v6 import cli

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc_info = cli.main(["info", "--json"])
        self.assertEqual(rc_info, 0)
        info_data = json.loads(buf.getvalue())
        # `amde-v6 info` reports the unified distribution version (`amde.__version__`).
        self.assertEqual(info_data["version"], amde.__version__)

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc_base = cli.main(["baselines", "--json"])
        self.assertEqual(rc_base, 0)
        self.assertEqual(len(json.loads(buf2.getvalue())), 9)

        buf3 = io.StringIO()
        with redirect_stdout(buf3):
            rc_ver = cli.main(["verify", "--baseline", "adam", "--json"])
        self.assertEqual(rc_ver, 0)
        self.assertTrue(json.loads(buf3.getvalue())["all_passed"])

        buf4 = io.StringIO()
        with redirect_stdout(buf4):
            rc_demo = cli.main(["demo", "--budget", "8", "--seed", "11", "--json"])
        self.assertEqual(rc_demo, 0)
        demo_data = json.loads(buf4.getvalue())
        self.assertLessEqual(demo_data["evals_consumed"], 8)
        self.assertIn("delta_t", demo_data["program_pretty"])

    def test_v6_works_without_optional_torch_or_posix_resource(self) -> None:
        import os
        import subprocess
        import sys

        code = (
            "import sys, importlib.abc, psutil\n"
            "class _Block(importlib.abc.MetaPathFinder):\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name in ('torch', 'resource') or name.startswith('torch.'):\n"
            "            raise ModuleNotFoundError(f'blocked {name}')\n"
            "        return None\n"
            "sys.meta_path.insert(0, _Block())\n"
            "import amde.v6\n"
            "from amde.v6 import cli\n"
            "assert cli.main(['info', '--json']) == 0\n"
            "assert cli.main(['verify', '--baseline', 'adam', '--json']) == 0\n"
        )
        env = os.environ.copy()
        repo_src = str(Path(__file__).resolve().parents[2] / "src")
        env["PYTHONPATH"] = repo_src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)


if __name__ == "__main__":
    unittest.main()
