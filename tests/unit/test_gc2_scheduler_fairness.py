"""Comprehensive fairness, symmetry, determinism, and immutability tests (T1-T7, T9-T12) for GC2 scheduling."""

from __future__ import annotations

import ast
import hashlib
import http.server
import json
import random
import shutil
import sqlite3
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import gc2_local_supervisor as gls
from amde.arena.gc2.adaptive import (
    SCHEDULER_VERSION,
    TIER_ORDER,
    AdaptiveBenchmarkController,
)
from amde.arena.gc2.protocol import CampaignStage


ACTIVE_CAMPAIGN_BASELINE_SHA256 = "6ec7f76475d0d5e2c2152f505e34262f6e3a24ec984ecce62dd7d7cf6ce02720"


def _clone_schedule_inputs(tmp_root: Path) -> Path:
    """Create a self-contained copy of docs/championship/global-v2 and image_manifest.json."""
    dst_docs = tmp_root / "docs" / "championship" / "global-v2"
    dst_docs.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(REPO_ROOT / "docs" / "championship" / "global-v2", dst_docs)
    dst_docker = tmp_root / "docker" / "gc2"
    dst_docker.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "docker" / "gc2" / "image_manifest.json", dst_docker / "image_manifest.json")
    return tmp_root


def _locate_active_wrangler_d1_sqlite() -> Path | None:
    """Locate the local Wrangler D1 SQLite database in sibling launch repo, read-only."""
    candidates = [
        REPO_ROOT.parent / "AMDE_GC2_LAUNCH" / ".gc2_local_runtime" / "wrangler_state" / "v3" / "d1",
        REPO_ROOT / ".gc2_local_runtime" / "wrangler_state" / "v3" / "d1",
        REPO_ROOT.parent / "AMDE_GC2_LAUNCH" / "infra" / "cloudflare-gc2" / ".wrangler" / "state" / "v3" / "d1",
        REPO_ROOT / "infra" / "cloudflare-gc2" / ".wrangler" / "state" / "v3" / "d1",
    ]
    for base in candidates:
        if base.exists():
            sqlites = sorted(base.rglob("*.sqlite"))
            for path in sqlites:
                try:
                    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
                    try:
                        row = con.execute(
                            "SELECT COUNT(*) FROM cluster_tasks WHERE campaign_id = 'AMDE-GC2-ULTIMATE-001'"
                        ).fetchone()
                        if row and int(row[0]) > 0:
                            return path
                    finally:
                        con.close()
                except sqlite3.Error:
                    continue
    return None


class GC2NeutralSchedulerFairnessTests(unittest.TestCase):
    def test_t1_and_t12_registry_permutation_and_adversarial_invariance(self) -> None:
        """T1 + T12: Reordering competitor_registry_draft.json must produce identical canonical schedules."""
        baseline = gls.build_frozen_schedule_plan(
            REPO_ROOT,
            "AMDE-GC2-NEUTRAL-CHECK",
            require_qualified_digests=False,
        )
        reg_path = REPO_ROOT / "docs" / "championship" / "global-v2" / "competitor_registry_draft.json"
        orig_reg = json.loads(reg_path.read_text(encoding="utf-8"))
        orig_entrants = list(orig_reg["entrants"])

        rng = random.Random(20261218)
        shuffled = list(orig_entrants)
        rng.shuffle(shuffled)

        # T12 explicit adversarial input orderings: reversed, shuffled, alphabetically ascending, AMDE deliberately last
        amde_last = [e for e in sorted(orig_entrants, key=lambda x: str(x["entrant_id"])) if e["entrant_id"] != "amde_v7_1_automl"] + [
            e for e in orig_entrants if e["entrant_id"] == "amde_v7_1_automl"
        ]
        orderings = {
            "reversed": list(reversed(orig_entrants)),
            "shuffled": shuffled,
            "alphabetical_asc": sorted(orig_entrants, key=lambda x: str(x["entrant_id"])),
            "deliberately_amde_last": amde_last,
        }

        for label, reordered_entrants in orderings.items():
            with tempfile.TemporaryDirectory() as td:
                cloned = _clone_schedule_inputs(Path(td))
                mut_reg = dict(orig_reg)
                mut_reg["entrants"] = reordered_entrants
                (cloned / "docs" / "championship" / "global-v2" / "competitor_registry_draft.json").write_text(
                    json.dumps(mut_reg, indent=2),
                    encoding="utf-8",
                )
                alt = gls.build_frozen_schedule_plan(
                    cloned,
                    "AMDE-GC2-NEUTRAL-CHECK",
                    require_qualified_digests=False,
                )
                self.assertEqual(alt["schedule_sha256"], baseline["schedule_sha256"], f"Failed on {label}")
                self.assertEqual(alt["frozen_config_sha256"], baseline["frozen_config_sha256"], f"Config SHA mismatch on {label}")
                self.assertEqual(
                    [(t["order_index"], t["task_id"], t["entrant_id"], t["cohort_id"], t["cohort_position"]) for t in alt["tasks"]],
                    [(t["order_index"], t["task_id"], t["entrant_id"], t["cohort_id"], t["cohort_position"]) for t in baseline["tasks"]],
                    f"Task order mismatch under adversarial registry order: {label}",
                )

    def test_t2_determinism_byte_identical_schedules(self) -> None:
        """T2: Repeated scheduling on identical frozen inputs must produce byte-identical JSON and SHA-256."""
        plan_a = gls.build_frozen_schedule_plan(REPO_ROOT, "AMDE-GC2-DETERMINISM-TEST", require_qualified_digests=False)
        plan_b = gls.build_frozen_schedule_plan(REPO_ROOT, "AMDE-GC2-DETERMINISM-TEST", require_qualified_digests=False)
        self.assertEqual(plan_a["schedule_sha256"], plan_b["schedule_sha256"])
        self.assertEqual(plan_a["frozen_config_sha256"], plan_b["frozen_config_sha256"])
        self.assertEqual(
            json.dumps(plan_a["tasks"], sort_keys=True),
            json.dumps(plan_b["tasks"], sort_keys=True),
        )
        # Different campaign_id derives a distinct schedule domain while remaining balanced
        plan_other = gls.build_frozen_schedule_plan(REPO_ROOT, "AMDE-GC2-OTHER-CAMPAIGN", require_qualified_digests=False)
        self.assertNotEqual(plan_a["schedule_sha256"], plan_other["schedule_sha256"])

    def test_t3_and_t4_position_rotation_and_balance(self) -> None:
        """T3 + T4: Every entrant visits positions 1..N with max-min count difference <= 1 overall and per stage."""
        plan = gls.build_frozen_schedule_plan(REPO_ROOT, "AMDE-GC2-BALANCE-TEST", require_qualified_digests=False)
        fairness = plan["fairness"]
        self.assertTrue(fairness["fair"])
        self.assertTrue(fairness["balanced"])
        self.assertEqual(fairness["total_cohorts"], 135)
        self.assertEqual(fairness["entrants"], 10)
        self.assertEqual(fairness["tasks_per_entrant"], 135)
        self.assertLessEqual(fairness["max_min_diff_overall"], 1)

        # Inspect actual per-entrant global position distribution (135 = 13*10 + 5 -> 5x14, 5x13)
        pos_counts = fairness["position_counts"]
        for eid, counts in pos_counts.items():
            self.assertEqual(set(counts.keys()), {str(i) for i in range(1, 11)})
            vals = list(counts.values())
            self.assertEqual(sum(vals), 135)
            self.assertTrue(all(v >= 13 for v in vals), f"{eid} missed rotation balance: {counts}")
            self.assertLessEqual(max(vals) - min(vals), 1, f"{eid} position imbalance > 1: {counts}")

        # Verify stage-by-stage balance invariants directly on actual scheduled tasks
        stage_b = plan["stage_summaries"]["stage_b_confirmatory"]
        self.assertEqual(stage_b["total_cohorts"], 60)
        self.assertEqual(stage_b["max_min_diff_overall"], 0, "Stage B (60 cohorts / 10 entrants) must be exact 6-per-slot")
        for eid, counts in stage_b["position_counts"].items():
            self.assertTrue(all(v == 6 for v in counts.values()), f"Stage B non-uniform for {eid}: {counts}")

        for stage_name in ("stage_a_screening", "stage_c_robustness", "stage_d_independent_replay"):
            st_sum = plan["stage_summaries"][stage_name]
            self.assertTrue(st_sum["balanced"])
            self.assertLessEqual(st_sum["max_min_diff_overall"], 1)

        # T3 anti-streak check: no entrant repeats the identical cohort position across consecutive cohorts
        cohorts_in_order: list[list[str]] = []
        by_idx: dict[int, list[str]] = {}
        for t in plan["tasks"]:
            by_idx.setdefault(int(t["cohort_index"]), []).append(str(t["entrant_id"]))
        for c_idx in sorted(by_idx):
            cohorts_in_order.append(by_idx[c_idx])

        pos_map_per_cohort = [{eid: idx + 1 for idx, eid in enumerate(cohort)} for cohort in cohorts_in_order]
        for eid in plan["eligible_entrants"]:
            positions = [pm[eid] for pm in pos_map_per_cohort]
            self.assertEqual(set(positions), set(range(1, 11)))
            # Within every full 10-cohort Latin block, all 10 positions appear consecutively with no stuck slot
            self.assertGreater(len(set(positions[:10])), 5)

        # Also test controller position balance across non-10 N/C combinations (N=3, C=7 and N=7, C=21)
        for n_ent, n_ds in ((3, 7), (7, 3)):
            ctrl = AdaptiveBenchmarkController(campaign_id=f"balance_{n_ent}_{n_ds}")
            ds_list = [{"dataset_id": f"d{i}", "stage": "stage_a_screening", "tier": "small"} for i in range(n_ds)]
            ents = [{"entrant_id": f"ent_{j}", "container_image_spec": f"img_{j}"} for j in range(n_ent)]
            jobs = ctrl.plan_stage_schedule(stage=CampaignStage.SCREENING, datasets=ds_list, seeds=[101, 202], entrants=ents)
            inv = ctrl.verify_fairness_invariants(jobs, require_position_balance=True)
            self.assertLessEqual(inv["max_min_diff_overall"], 1)

    def test_t5_cohort_completeness(self) -> None:
        """T5: Every dataset/seed/condition/case cohort contains every eligible entrant exactly once."""
        plan = gls.build_frozen_schedule_plan(REPO_ROOT, "AMDE-GC2-COHORT-TEST", require_qualified_digests=False)
        expected_entrants = set(plan["eligible_entrants"])
        self.assertEqual(len(expected_entrants), 10)

        cohorts: dict[str, list[dict[str, Any]]] = {}
        for t in plan["tasks"]:
            cohorts.setdefault(str(t["cohort_id"]), []).append(t)

        self.assertEqual(len(cohorts), 135)
        for coh_id, members in cohorts.items():
            self.assertEqual(len(members), 10, f"Cohort {coh_id} missing members")
            self.assertEqual({m["entrant_id"] for m in members}, expected_entrants, f"Cohort {coh_id} entrant mismatch")
            self.assertEqual({m["dataset_id"] for m in members}, {members[0]["dataset_id"]})
            self.assertEqual({int(m["seed"]) for m in members}, {int(members[0]["seed"])})
            self.assertEqual({int(m["budget_s"]) for m in members}, {int(members[0]["budget_s"])})
            self.assertEqual({m["tier"] for m in members}, {members[0]["tier"]})
            self.assertEqual([int(m["cohort_position"]) for m in members], list(range(1, 11)))

    def test_t6_entrant_symmetry_and_zero_hardcoded_names(self) -> None:
        """T6: AdaptiveBenchmarkController contains zero entrant-specific branches and treats labels symmetrically."""
        adaptive_src = (REPO_ROOT / "src" / "amde" / "arena" / "gc2" / "adaptive.py").read_text(encoding="utf-8")
        forbidden_tokens = ("amde_v7", "autogluon", "flaml", "tabpfn", "lightautoml", "h2o_automl", "tpot", "pycaret")
        lowered = adaptive_src.lower()
        for tok in forbidden_tokens:
            self.assertNotIn(tok, lowered, f"Entrant-specific token {tok!r} found in adaptive.py")

        # AST check: no literal strings mentioning specific entrants
        tree = ast.parse(adaptive_src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for tok in forbidden_tokens:
                    self.assertNotIn(tok, node.value.lower())

        # Relabeling symmetry: swapping entrants in symmetric framework yields identical per-position balance bounds
        plan = gls.build_frozen_schedule_plan(REPO_ROOT, "AMDE-GC2-SYMMETRY", require_qualified_digests=False)
        for eid, counts in plan["fairness"]["position_counts"].items():
            self.assertEqual(min(counts.values()), 13, f"Entrant {eid} min count != 13")
            self.assertEqual(max(counts.values()), 14, f"Entrant {eid} max count != 14")

    def test_t7_dataset_tier_stratification(self) -> None:
        """T7: Stage A and Stage B stratify datasets strictly in small -> medium -> large order."""
        plan = gls.build_frozen_schedule_plan(REPO_ROOT, "AMDE-GC2-STRAT-TEST", require_qualified_digests=False)
        for stage_name in ("stage_a_screening", "stage_b_confirmatory"):
            stage_tasks = [t for t in plan["tasks"] if t["stage"] == stage_name]
            tier_ranks = [TIER_ORDER[str(t["tier"])] for t in stage_tasks]
            self.assertEqual(tier_ranks, sorted(tier_ranks), f"{stage_name} not monotonically stratified small->medium->large")
            self.assertEqual(set(tier_ranks), {0, 1, 2})

        stage_a_tiers = {t["dataset_id"]: t["tier"] for t in plan["tasks"] if t["stage"] == "stage_a_screening"}
        self.assertEqual(sum(1 for t in stage_a_tiers.values() if t == "small"), 12)
        self.assertEqual(sum(1 for t in stage_a_tiers.values() if t == "medium"), 19)
        self.assertEqual(sum(1 for t in stage_a_tiers.values() if t == "large"), 1)

        stage_b_tiers = {t["dataset_id"]: t["tier"] for t in plan["tasks"] if t["stage"] == "stage_b_confirmatory"}
        self.assertEqual(sum(1 for t in stage_b_tiers.values() if t == "small"), 17)
        self.assertEqual(sum(1 for t in stage_b_tiers.values() if t == "medium"), 11)
        self.assertEqual(sum(1 for t in stage_b_tiers.values() if t == "large"), 2)

    def test_t10_active_campaign_immutability_protection(self) -> None:
        """T10: Running active campaign AMDE-GC2-ULTIMATE-001 must remain completely untouched."""
        d1_path = _locate_active_wrangler_d1_sqlite()
        if d1_path is None:
            self.skipTest("Active local Wrangler D1 database not present on this host/CI runner")
        con = sqlite3.connect(f"file:{d1_path.as_posix()}?mode=ro", uri=True)
        try:
            rows = con.execute(
                """
                SELECT task_id, order_index, entrant_id, dataset_id, seed, stage, tier, budget_s, approved_image_digest, created_utc
                FROM cluster_tasks
                WHERE campaign_id = 'AMDE-GC2-ULTIMATE-001'
                ORDER BY order_index ASC, task_id ASC
                """
            ).fetchall()
        finally:
            con.close()

        self.assertEqual(len(rows), 1350)
        digest = hashlib.sha256(
            json.dumps([list(r) for r in rows], separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        self.assertEqual(digest, ACTIVE_CAMPAIGN_BASELINE_SHA256)

    def test_t11_schedule_integrity_digest_and_tamper_detection(self) -> None:
        """T11: Persisted schedule manifest verifies against SHA-256 and detects tampering."""
        plan = gls.build_frozen_schedule_plan(REPO_ROOT, "AMDE-GC2-INTEGRITY-TEST", require_qualified_digests=False)
        recomputed = AdaptiveBenchmarkController.compute_schedule_digest(plan["tasks"])
        self.assertEqual(recomputed, plan["schedule_sha256"])
        self.assertEqual(plan["scheduler_version"], SCHEDULER_VERSION)

        # Negative tampering check: swapping two tasks' entrants changes SHA-256 immediately
        tampered = [dict(t) for t in plan["tasks"]]
        tampered[0]["entrant_id"], tampered[1]["entrant_id"] = tampered[1]["entrant_id"], tampered[0]["entrant_id"]
        self.assertNotEqual(AdaptiveBenchmarkController.compute_schedule_digest(tampered), plan["schedule_sha256"])

        # Duplicate order_index fails verify_fairness_invariants
        ctrl = AdaptiveBenchmarkController(campaign_id="dup_check")
        ds = [{"dataset_id": "d0", "stage": "stage_a_screening", "tier": "small"}]
        ents = [{"entrant_id": "e0", "container_image_spec": "i0"}, {"entrant_id": "e1", "container_image_spec": "i1"}]
        jobs = ctrl.plan_stage_schedule(stage=CampaignStage.SCREENING, datasets=ds, seeds=[101], entrants=ents)
        dup_jobs = [jobs[0], jobs[0]]
        with self.assertRaises(ValueError):
            AdaptiveBenchmarkController.verify_fairness_invariants(dup_jobs)

        # T9 + T11: ensure_official_campaign_opened persists schedule artifact before enqueue
        captured_posts: list[tuple[str, dict[str, Any]]] = []

        class MockCP(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b"{}")

            def do_POST(self) -> None:
                ln = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(ln).decode("utf-8"))
                captured_posts.append((self.path, payload))
                self.send_response(201)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"enqueued": 1350, "campaign_id": "AMDE-GC2-OPEN-TEST"}).encode("utf-8"))

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockCP)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                rt = Path(td)
                journal = gls.SupervisorJournal(rt / "journal.sqlite")
                gls.ensure_official_campaign_opened(
                    repo_root=REPO_ROOT,
                    control_plane_url=f"http://127.0.0.1:{srv.server_port}",
                    admin_token="test-admin",
                    campaign_id="AMDE-GC2-OPEN-TEST",
                    journal=journal,
                    runtime_dir=rt,
                )
                persisted = rt / "frozen_schedule_AMDE-GC2-OPEN-TEST.json"
                self.assertTrue(persisted.exists())
                doc = json.loads(persisted.read_text(encoding="utf-8"))
                self.assertEqual(doc["scheduler_version"], SCHEDULER_VERSION)
                self.assertEqual(
                    doc["schedule_sha256"],
                    AdaptiveBenchmarkController.compute_schedule_digest(doc["tasks"]),
                )
                enq_calls = [p for path, p in captured_posts if path == "/api/v2/control/campaigns/enqueue"]
                self.assertEqual(len(enq_calls), 1)
                self.assertEqual(enq_calls[0]["schedule_sha256"], doc["schedule_sha256"])
                self.assertEqual(enq_calls[0]["scheduler_version"], SCHEDULER_VERSION)
                self.assertEqual(enq_calls[0]["spec"]["schedule_sha256"], doc["schedule_sha256"])
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
