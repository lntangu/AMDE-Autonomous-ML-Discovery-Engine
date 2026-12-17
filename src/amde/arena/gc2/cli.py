"""CLI entrypoints for AMDE Global Championship II validation and Observatory server."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from ..artifacts.hashing import safe_json_dumps
from .budget import validate_campaign_budget_spec
from .protocol import CampaignStage, validate_protocol_spec
from .registry import validate_competitor_registry
from .store import ObservatoryStore, seed_demo_vertical_slice


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="amde-gc2", description="AMDE Global Championship II CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_proto = sub.add_parser("validate-protocol", help="Validate protocol_version_draft.json")
    p_proto.add_argument("--file", required=True, type=Path)

    p_reg = sub.add_parser("validate-registry", help="Validate competitor_registry_draft.json against schema")
    p_reg.add_argument("--file", required=True, type=Path)
    p_reg.add_argument("--schema", required=True, type=Path)

    p_bud = sub.add_parser("validate-budget", help="Validate benchmark_campaign_1367.yaml arithmetic & disjointness")
    p_bud.add_argument("--file", required=True, type=Path)

    p_seed = sub.add_parser("seed-demo", help="Seed DEMO — NON-OFFICIAL vertical slice SQLite DB + snapshot")
    p_seed.add_argument("--db", required=True, type=Path)
    p_seed.add_argument("--evidence-root", required=True, type=Path)
    p_seed.add_argument("--registry", required=True, type=Path)
    p_seed.add_argument("--campaign", required=True, type=Path)
    p_seed.add_argument("--event-schema", type=Path, default=None)
    p_seed.add_argument("--snapshot-out", type=Path, default=None)

    p_chain = sub.add_parser("verify-chain", help="Verify SHA-256 Observatory event hash chain")
    p_chain.add_argument("--db", required=True, type=Path)

    p_srv = sub.add_parser("serve-observatory", help="Launch read-only FastAPI + SSE Observatory server (official-only by default)")
    p_srv.add_argument("--db", required=True, type=Path)
    p_srv.add_argument("--static-dir", type=Path, default=Path("web/observatory"))
    p_srv.add_argument("--repo-root", type=Path, default=Path("."))
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8052)
    p_srv.add_argument("--include-demo", action="store_true", help="Explicitly include DEMO_NON_OFFICIAL records for local development")
    p_srv.add_argument("--official-only", action="store_true", help="Exclude DEMO_NON_OFFICIAL records from API (default)")

    p_pre = sub.add_parser("preflight", help="Run fail-closed 10-gate GC2 campaign readiness preflight check")
    p_pre.add_argument("--repo-root", type=Path, default=Path("."))
    p_pre.add_argument("--mode", default="OFFICIAL_SANDBOXED", choices=["OFFICIAL_SANDBOXED", "LOCAL_SMOKE_NON_OFFICIAL"])

    p_smk = sub.add_parser("run-local-smoke", help="Run DEMO — NON-OFFICIAL local smoke campaign with real telemetry")
    p_smk.add_argument("--db", required=True, type=Path)
    p_smk.add_argument("--evidence-root", type=Path, default=None)
    p_smk.add_argument("--repo-root", type=Path, default=Path("."))
    p_smk.add_argument("--entrants", nargs="+", default=["amde_v7_1_automl"])
    p_smk.add_argument("--budget-s", type=float, default=4.0)

    p_dry = sub.add_parser("run-staged-dry-run", help="Run DRY-RUN TEST (DEMO_NON_OFFICIAL) on staged OpenML dataset(s)")
    p_dry.add_argument("--db", required=True, type=Path)
    p_dry.add_argument("--evidence-root", type=Path, default=None)
    p_dry.add_argument("--staging-dir", type=Path, default=None)
    p_dry.add_argument("--repo-root", type=Path, default=Path("."))
    p_dry.add_argument("--entrants", nargs="+", default=["amde_v7_1_automl"])
    p_dry.add_argument("--datasets", nargs="+", default=["oml_diabetes"])
    p_dry.add_argument("--seeds", nargs="+", type=int, default=[101])
    p_dry.add_argument("--budget-s", type=float, default=5.0)

    p_probe = sub.add_parser("probe-providers", help="Probe authentication and runtime qualification state for federated providers")
    p_probe.add_argument("--repo-root", type=Path, default=Path("."))

    p_cseed = sub.add_parser("cluster-seed", help="Seed federated cluster tasks into local SQLite control plane")
    p_cseed.add_argument("--db", required=True, type=Path)
    p_cseed.add_argument("--repo-root", type=Path, default=Path("."))
    p_cseed.add_argument("--campaign-id", required=True)
    p_cseed.add_argument("--officiality", default="DEMO_NON_OFFICIAL", choices=["DEMO_NON_OFFICIAL", "OFFICIAL_SANDBOXED"])
    p_cseed.add_argument(
        "--stage",
        default=CampaignStage.SCREENING.value,
        choices=["stage_a_screening", "stage_b_confirmatory", "stage_c_robustness", "stage_d_independent_replay"],
    )
    p_cseed.add_argument("--entrants", nargs="+", default=["amde_v7_1_automl"])
    p_cseed.add_argument("--datasets", nargs="+", default=["oml_diabetes"])
    p_cseed.add_argument("--seeds", nargs="+", type=int, default=[101])
    p_cseed.add_argument("--num-shards", type=int, default=4)

    p_cstat = sub.add_parser("cluster-status", help="Inspect federated cluster status from local DB or remote Control Plane URL")
    p_cstat.add_argument("--db", type=Path, default=None)
    p_cstat.add_argument("--control-plane-url", default=None)
    p_cstat.add_argument("--campaign-id", default=None)
    p_cstat.add_argument("--include-demo", action="store_true", help="Include DEMO_NON_OFFICIAL runs and telemetry")

    p_cwork = sub.add_parser("cluster-worker", help="Run a federated cluster worker against local DB or remote Control Plane URL")
    p_cwork.add_argument("--worker-id", required=True)
    p_cwork.add_argument("--provider", required=True)
    p_cwork.add_argument("--control-plane-url", default=None)
    p_cwork.add_argument("--db", type=Path, default=None)
    p_cwork.add_argument("--campaign-id", default=None)
    p_cwork.add_argument("--officiality", default="DEMO_NON_OFFICIAL")
    p_cwork.add_argument("--shard-id", type=int, default=None)
    p_cwork.add_argument("--max-tasks", type=int, default=4)
    p_cwork.add_argument("--runtime-qualification", default="RUNC_TIER1_ONLY")
    p_cwork.add_argument("--official-auth", default="NON_OFFICIAL_ONLY")
    p_cwork.add_argument("--vcpu-count", type=int, default=4)
    p_cwork.add_argument("--available-ram-gb", type=float, default=8.0)
    p_cwork.add_argument("--repo-root", type=Path, default=Path("."))
    p_cwork.add_argument("--staging-dir", type=Path, default=None)
    p_cwork.add_argument("--evidence-root", type=Path, default=None)
    p_cwork.add_argument("--use-container", action="store_true", help="Execute entrants inside Docker/gVisor containers")
    p_cwork.add_argument("--submit-artifacts-only", action="store_true", help="Submit prediction artifacts without referee scoring")
    p_cwork.add_argument("--synthetic-demo-only", action="store_true", help="Connectivity ping only (DEMO_NON_OFFICIAL exclusively; forbidden for official)")
    p_cwork.add_argument("--allow-insecure-http", action="store_true", help="Isolated local HTTP test servers only (127.0.0.1/localhost)")

    p_ref = sub.add_parser("referee-evaluate", help="Run trusted referee scoring on local DB or remote Control Plane EVALUATING artifacts")
    p_ref.add_argument("--db", type=Path, default=None)
    p_ref.add_argument("--control-plane-url", default=None)
    p_ref.add_argument("--task-id", default=None)
    p_ref.add_argument("--campaign-id", default=None)
    p_ref.add_argument("--officiality", default=None)
    p_ref.add_argument("--max-tasks", type=int, default=10)
    p_ref.add_argument("--repo-root", type=Path, default=Path("."))
    p_ref.add_argument("--staging-dir", type=Path, default=None)
    p_ref.add_argument("--evidence-root", type=Path, default=None)
    p_ref.add_argument("--referee-id", default="gc2_trusted_referee")
    p_ref.add_argument("--referee-token-env", default="GC2_REFEREE_TOKEN")
    p_ref.add_argument("--referee-oidc-env", default="GC2_REFEREE_OIDC_TOKEN")
    p_ref.add_argument("--allow-insecure-http", action="store_true", help="Isolated local HTTP test servers only (127.0.0.1/localhost)")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "validate-protocol":
        raw = json.loads(args.file.read_text(encoding="utf-8"))
        errs = validate_protocol_spec(raw)
        print(safe_json_dumps({"valid": len(errs) == 0, "errors": errs}))
        return 0 if not errs else 1

    if args.command == "validate-registry":
        reg = json.loads(args.file.read_text(encoding="utf-8"))
        schema = json.loads(args.schema.read_text(encoding="utf-8"))
        summary = validate_competitor_registry(reg, schema)
        print(safe_json_dumps({"valid": summary["valid"], "eligible_main_track_count": summary["eligible_main_track_count"], "eligible_main_track_ids": summary["eligible_main_track_ids"]}))
        return 0

    if args.command == "validate-budget":
        spec = yaml.safe_load(args.file.read_text(encoding="utf-8"))
        summary = validate_campaign_budget_spec(spec)
        print(safe_json_dumps(summary))
        return 0

    if args.command == "seed-demo":
        res = seed_demo_vertical_slice(
            db_path=args.db,
            evidence_root=args.evidence_root,
            registry_path=args.registry,
            campaign_yaml_path=args.campaign,
            event_schema_path=args.event_schema,
            snapshot_output_path=args.snapshot_out,
        )
        print(safe_json_dumps(res))
        return 0

    if args.command == "verify-chain":
        store = ObservatoryStore(args.db)
        res = store.verify_event_chain()
        print(safe_json_dumps(res))
        return 0 if res["valid"] else 1

    if args.command == "serve-observatory":
        import uvicorn

        from .api import create_observatory_app

        store = ObservatoryStore(args.db)
        include_demo = bool(args.include_demo) and not bool(args.official_only)
        app = create_observatory_app(
            store,
            static_dir=args.static_dir,
            include_demo=include_demo,
            repo_root=args.repo_root.resolve(),
        )
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
        return 0

    if args.command == "preflight":
        from .runner import evaluate_campaign_preflight

        rep = evaluate_campaign_preflight(args.repo_root.resolve(), mode=args.mode)
        print(safe_json_dumps(rep))
        ok = rep["ready_for_local_smoke"] if args.mode == "LOCAL_SMOKE_NON_OFFICIAL" else rep["ready_for_official_campaign"]
        return 0 if ok else 2

    if args.command == "run-local-smoke":
        from .runner import run_local_smoke_campaign

        res = run_local_smoke_campaign(
            repo_root=args.repo_root.resolve(),
            db_path=args.db,
            evidence_root=args.evidence_root,
            entrants=args.entrants,
            budget_s=float(args.budget_s),
        )
        print(safe_json_dumps(res))
        return 0 if res.get("event_chain_valid") else 1

    if args.command == "run-staged-dry-run":
        from .runner import run_staged_dry_run_campaign

        res = run_staged_dry_run_campaign(
            repo_root=args.repo_root.resolve(),
            db_path=args.db,
            evidence_root=args.evidence_root,
            staging_dir=args.staging_dir,
            entrants=args.entrants,
            dataset_ids=args.datasets,
            seeds=args.seeds,
            budget_s=float(args.budget_s),
        )
        print(safe_json_dumps(res))
        return 0 if (res.get("event_chain_valid") and res.get("bundles_all_verified")) else 1

    if args.command == "probe-providers":
        from .providers import probe_all_providers

        out = probe_all_providers(repo_root=args.repo_root.resolve())
        print(safe_json_dumps(out))
        return 0

    if args.command == "cluster-seed":
        from .cluster import ClusterTaskRegistry
        from .protocol import CampaignStage, DataOfficiality

        root = args.repo_root.resolve()
        gc2_docs = root / "docs" / "championship" / "global-v2"
        reg_doc = json.loads((gc2_docs / "competitor_registry_draft.json").read_text(encoding="utf-8"))
        ds_doc = json.loads((gc2_docs / "dataset_staging_manifest.json").read_text(encoding="utf-8"))
        want_entrants = set(args.entrants)
        want_datasets = set(args.datasets)
        roster = [e for e in reg_doc.get("entrants", []) if e.get("entrant_id") in want_entrants]
        ds = []
        for d in ds_doc.get("datasets", []):
            if d.get("dataset_id") in want_datasets:
                row = dict(d)
                row.setdefault("tier", row.get("budget_tier", "medium"))
                ds.append(row)
        if not roster or not ds:
            print(safe_json_dumps({"error": "No matching entrants or datasets in frozen manifests."}))
            return 2
        reg = ClusterTaskRegistry(args.db)
        out = reg.enqueue_stage_tasks(
            campaign_id=args.campaign_id,
            officiality=DataOfficiality(args.officiality),
            stage=CampaignStage(args.stage),
            datasets=ds,
            seeds=args.seeds,
            entrants=roster,
            num_shards=int(args.num_shards),
        )
        print(safe_json_dumps(out))
        return 0

    if args.command == "cluster-status":
        if args.control_plane_url:
            import httpx

            url = f"{args.control_plane_url.rstrip('/')}/api/v2/cluster/status"
            params: dict[str, Any] = {}
            if args.campaign_id:
                params["campaign_id"] = args.campaign_id
            if args.include_demo:
                params["include_demo"] = "1"
            resp = httpx.get(url, params=params, timeout=15.0)
            resp.raise_for_status()
            print(safe_json_dumps(resp.json()))
            return 0
        if args.db is None:
            print(safe_json_dumps({"error": "Specify --db or --control-plane-url."}))
            return 2
        from .cluster import ClusterTaskRegistry

        reg = ClusterTaskRegistry(args.db)
        print(safe_json_dumps(reg.get_cluster_status(campaign_id=args.campaign_id, include_demo=bool(args.include_demo))))
        return 0

    if args.command == "referee-evaluate":
        repo_root = Path(args.repo_root).resolve()
        if args.control_plane_url:
            from .remote_referee import RemoteRefereeClient, resolve_referee_session_token

            try:
                ref_tok = resolve_referee_session_token(
                    control_plane_url=args.control_plane_url,
                    env_var=str(args.referee_token_env),
                    oidc_env_var=str(args.referee_oidc_env),
                    referee_id=args.referee_id,
                    campaign_id=args.campaign_id,
                    officiality=args.officiality,
                    allow_insecure_http=bool(args.allow_insecure_http),
                )
                client = RemoteRefereeClient(
                    control_plane_url=args.control_plane_url,
                    referee_token=ref_tok,
                    repo_root=repo_root,
                    staging_dir=args.staging_dir,
                    evidence_root=args.evidence_root,
                    referee_id=args.referee_id,
                    allow_insecure_http=bool(args.allow_insecure_http),
                )
            except (PermissionError, ValueError) as exc:
                print(safe_json_dumps({"error": str(exc)}))
                return 2
            evaluated_list = client.run_until_empty(
                task_id=args.task_id,
                campaign_id=args.campaign_id,
                officiality=args.officiality,
                max_tasks=int(args.max_tasks),
            )
            print(safe_json_dumps({"referee_id": args.referee_id, "evaluated": len(evaluated_list), "results": evaluated_list}))
            return 0

        if args.db is None or not args.task_id:
            print(safe_json_dumps({"error": "Local referee-evaluate requires --db and --task-id, or pass --control-plane-url."}))
            return 2

        from .cluster import ClusterTaskRegistry
        from .datasets import load_staged_dataset_splits

        reg = ClusterTaskRegistry(args.db)
        with reg.store._connect() as conn:
            trow = conn.execute("SELECT dataset_id, seed, task_type, primary_metric, stage FROM cluster_tasks WHERE task_id = ?", (args.task_id,)).fetchone()
        if trow is None:
            print(safe_json_dumps({"error": f"Unknown task_id {args.task_id!r}"}))
            return 2
        ds_manifest = repo_root / "docs" / "championship" / "global-v2" / "dataset_staging_manifest.json"
        ds_data = load_staged_dataset_splits(
            str(trow["dataset_id"]),
            staging_dir=args.staging_dir,
            manifest_path=ds_manifest if ds_manifest.is_file() else None,
            seed=int(trow["seed"]),
            verify_hash=True,
        )
        if str(trow["task_type"]) != str(ds_data["task_type"]) or str(trow["primary_metric"]) != str(ds_data["primary_metric"]):
            print(safe_json_dumps({"error": "Task registry metadata contradicts authoritative dataset manifest."}))
            return 2
        evaluated = reg.referee_evaluate_task(
            task_id=args.task_id,
            y_test=ds_data["y_test"],
            y_train=ds_data["y_train"],
            repo_root=repo_root,
            evidence_root=args.evidence_root,
            referee_id=args.referee_id,
        )
        print(safe_json_dumps(evaluated))
        return 0

    if args.command == "cluster-worker":
        import hashlib
        import os
        import tempfile

        from ..artifacts.hashing import canonical_json_sha256
        from .cluster import (
            ClusterTaskRegistry,
            FederatedWorkerClient,
            OfficialExecutionAuth,
            ProviderAuthState,
            RuntimeQualificationState,
        )
        from .datasets import default_staging_dir
        from .protocol import DataOfficiality
        from .runner import GC2CampaignRunner, probe_live_gvisor_runtime, referee_score_prediction_artifact

        officiality = DataOfficiality(str(args.officiality)).value
        if args.synthetic_demo_only and officiality == DataOfficiality.OFFICIAL_SANDBOXED.value:
            print(safe_json_dumps({"error": "SYNTHETIC_CONNECTIVITY_PING / --synthetic-demo-only is strictly forbidden for OFFICIAL_SANDBOXED."}))
            return 2

        if officiality == DataOfficiality.OFFICIAL_SANDBOXED.value:
            gvisor_ok, gvisor_detail = probe_live_gvisor_runtime()
            if not gvisor_ok:
                print(safe_json_dumps({"error": "OFFICIAL_SANDBOXED failed closed: live gVisor runsc runtime unavailable.", "detail": gvisor_detail}))
                return 2
            if args.runtime_qualification != RuntimeQualificationState.QUALIFIED_GVISOR_SANDBOXED.value:
                print(safe_json_dumps({"error": "OFFICIAL_SANDBOXED requires --runtime-qualification QUALIFIED_GVISOR_SANDBOXED."}))
                return 2
            if args.official_auth != OfficialExecutionAuth.OFFICIAL_AUTHORIZED.value:
                print(safe_json_dumps({"error": "OFFICIAL_SANDBOXED requires --official-auth OFFICIAL_AUTHORIZED."}))
                return 2
            effective_qual = RuntimeQualificationState.QUALIFIED_GVISOR_SANDBOXED
            effective_auth = OfficialExecutionAuth.OFFICIAL_AUTHORIZED
        else:
            effective_qual = RuntimeQualificationState(args.runtime_qualification)
            # Never elevate a DEMO_NON_OFFICIAL worker to OFFICIAL_AUTHORIZED.
            effective_auth = OfficialExecutionAuth.NON_OFFICIAL_ONLY

        token = os.environ.get("GC2_WORKER_TOKEN")
        if not token and officiality == DataOfficiality.OFFICIAL_SANDBOXED.value:
            token = os.environ.get("GC2_OFFICIAL_CONTROL_TOKEN")
        token = token or os.environ.get("GC2_CONTROL_TOKEN")
        reg = ClusterTaskRegistry(args.db) if (args.db is not None and not args.control_plane_url) else None
        client = FederatedWorkerClient(
            worker_id=args.worker_id,
            provider=args.provider,
            auth_state=ProviderAuthState.AUTHENTICATED,
            runtime_qualification=effective_qual,
            official_auth=effective_auth,
            vcpu_count=int(args.vcpu_count),
            available_ram_gb=float(args.available_ram_gb),
            registry=reg,
            control_plane_url=args.control_plane_url,
            control_token=token,
            allow_insecure_http=bool(args.allow_insecure_http),
        )

        repo_root = Path(args.repo_root).resolve()
        use_remote_artifact_only = bool(args.submit_artifacts_only or (args.control_plane_url and officiality == DataOfficiality.OFFICIAL_SANDBOXED.value))

        if args.synthetic_demo_only:
            def _exec_task(task: dict[str, Any]) -> dict[str, Any]:
                if str(task.get("officiality")) == DataOfficiality.OFFICIAL_SANDBOXED.value:
                    raise RuntimeError("SYNTHETIC_CONNECTIVITY_PING refused on OFFICIAL_SANDBOXED task.")
                h = hashlib.sha256(f"{task['task_id']}:{args.worker_id}:{args.provider}".encode()).hexdigest()
                score = round(0.72 + (int(h[:4], 16) % 200) / 1000.0, 4)
                evidence = {
                    "task_id": task["task_id"],
                    "worker_id": args.worker_id,
                    "provider": args.provider,
                    "officiality": task.get("officiality"),
                    "execution_kind": "SYNTHETIC_CONNECTIVITY_PING",
                    "synthetic_demo_only": True,
                    "referee_evaluated": False,
                    "score": score,
                }
                bundle_sha = canonical_json_sha256(evidence)
                return {
                    "state": "COMPLETED",
                    "score": score,
                    "skill_score": round((score - 0.5) / 0.5, 4),
                    "baseline_score": 0.5,
                    "train_time_s": 0.0,
                    "peak_rss_mb": 0.0,
                    "cpu_pct": 0.0,
                    "bundle_sha256": bundle_sha,
                    "evidence_payload": {**evidence, "expected_sha256": bundle_sha},
                }

            results = client.run_until_empty(
                executor=_exec_task,
                campaign_id=args.campaign_id,
                officiality=officiality,
                shard_id=args.shard_id,
                max_tasks=int(args.max_tasks),
            )
        else:
            tmp_ctx = tempfile.TemporaryDirectory(prefix="gc2_worker_") if reg is None else None
            try:
                worker_store = reg.store if reg is not None else ObservatoryStore(Path(tmp_ctx.name) / "worker.sqlite")
                runner = GC2CampaignRunner(
                    repo_root=repo_root,
                    store=worker_store,
                    evidence_root=args.evidence_root,
                    campaign_id=args.campaign_id or "gc2_worker_campaign",
                    officiality=officiality,
                    staging_dir=args.staging_dir or default_staging_dir(),
                )

                def _exec_real_task(task: dict[str, Any]) -> dict[str, Any]:
                    task_officiality = str(task.get("officiality") or officiality)
                    if task_officiality == DataOfficiality.OFFICIAL_SANDBOXED.value and officiality != DataOfficiality.OFFICIAL_SANDBOXED.value:
                        raise RuntimeError("Non-official worker cannot execute OFFICIAL_SANDBOXED task.")
                    executed = runner.execute_worker_task(
                        task,
                        worker_id=args.worker_id,
                        use_container=bool(args.use_container or task_officiality == DataOfficiality.OFFICIAL_SANDBOXED.value),
                        require_gvisor=(task_officiality == DataOfficiality.OFFICIAL_SANDBOXED.value),
                    )
                    artifact = executed["artifact"]
                    if use_remote_artifact_only:
                        return {"artifact_only": True, "artifact": artifact}
                    return referee_score_prediction_artifact(
                        artifact,
                        y_test=executed["y_test"],
                        y_train=executed["y_train"],
                        repo_root=repo_root,
                        evidence_root=runner.evidence_root,
                        expected_task_type=str(executed.get("task_type") or task.get("task_type") or "") or None,
                        expected_primary_metric=str(executed.get("primary_metric") or task.get("primary_metric") or "") or None,
                        expected_dataset_id=str(task["dataset_id"]),
                        expected_campaign_id=str(task["campaign_id"]),
                        expected_stage=str(task["stage"]),
                        expected_officiality=task_officiality,
                        expected_seed=int(task["seed"]),
                        expected_entrant_id=str(task["entrant_id"]),
                    )

                results = client.run_until_empty(
                    executor=_exec_real_task,
                    campaign_id=args.campaign_id,
                    officiality=officiality,
                    shard_id=args.shard_id,
                    max_tasks=int(args.max_tasks),
                )
            finally:
                if tmp_ctx is not None:
                    tmp_ctx.cleanup()

        print(safe_json_dumps({"worker_id": args.worker_id, "provider": args.provider, "completed": len(results), "results": results}))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
