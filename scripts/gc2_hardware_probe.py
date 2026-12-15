"""R4 Bounded Host / WSL2 / Docker / Staged-Data / Adapter Probe for AMDE GC2 One-Day."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from amde.arena.gc2.contextual import extract_training_context  # noqa: E402
from amde.arena.gc2.datasets import build_split_indices, load_dataframe_preserving_dtypes  # noqa: E402
from amde.arena.gc2.feasibility import (  # noqa: E402
    DEFAULT_CONTAINER_SPAWN_OVERHEAD_S,
    DEFAULT_STARTUP_OVERHEADS_S,
    model_24h_feasibility,
    probe_local_hardware,
)
from amde.arena.gc2.one_day_protocol import GC2_ONE_DAY_PROTOCOL_VERSION  # noqa: E402


MAIN_TRACK_ENTRANTS: tuple[str, ...] = (
    "autogluon_tabular",
    "flaml_automl",
    "lightautoml",
    "mljar_supervised",
    "h2o_automl_oss",
    "fedot_automl",
    "tpot2_automl",
    "pycaret_core",
    "bluecast_automl",
    "amde_v7_1_automl",
)

# Qualified Linux container startup + 12-16s smoke runtimes from docs/championship/global-v2/15_RESOURCE_AND_COST_MODEL.md
QUALIFIED_LINUX_CONTAINER_BASELINES: dict[str, dict[str, Any]] = {
    "amde_v7_1_automl": {
        "startup_overhead_s": 4.0,
        "smoke_wall_s": {"binary": 6.4, "multiclass": 15.5, "regression": 12.8},
        "source": "docs/championship/global-v2/15_RESOURCE_AND_COST_MODEL.md",
    },
    "lightautoml": {
        "startup_overhead_s": 3.0,
        "smoke_wall_s": {"binary": 9.0, "multiclass": 3.7, "regression": 2.8},
        "source": "docs/championship/global-v2/15_RESOURCE_AND_COST_MODEL.md",
    },
    "pycaret_core": {
        "startup_overhead_s": 4.0,
        "smoke_wall_s": {"binary": 7.9, "multiclass": 7.7, "regression": 6.4},
        "source": "docs/championship/global-v2/15_RESOURCE_AND_COST_MODEL.md",
    },
    "autogluon_tabular": {
        "startup_overhead_s": 6.0,
        "smoke_wall_s": {"binary": 9.8, "multiclass": 16.6, "regression": 16.3},
        "source": "docs/championship/global-v2/15_RESOURCE_AND_COST_MODEL.md",
    },
    "flaml_automl": {
        "startup_overhead_s": 2.0,
        "smoke_wall_s": {"binary": 12.0, "multiclass": 12.0, "regression": 12.0},
        "source": "docs/championship/global-v2/15_RESOURCE_AND_COST_MODEL.md",
    },
    "bluecast_automl": {
        "startup_overhead_s": 4.0,
        "smoke_wall_s": {"binary": 12.3, "multiclass": 12.7, "regression": 14.6},
        "source": "docs/championship/global-v2/15_RESOURCE_AND_COST_MODEL.md",
    },
    "mljar_supervised": {
        "startup_overhead_s": 8.0,
        "smoke_wall_s": {"binary": 24.2, "multiclass": 15.7, "regression": 12.4},
        "source": "docs/championship/global-v2/15_RESOURCE_AND_COST_MODEL.md",
    },
    "tpot2_automl": {
        "startup_overhead_s": 28.0,
        "smoke_wall_s": {"binary": 29.8, "multiclass": 27.7, "regression": 27.4},
        "source": "docs/championship/global-v2/15_RESOURCE_AND_COST_MODEL.md",
    },
    "fedot_automl": {
        "startup_overhead_s": 30.0,
        "smoke_wall_s": {"binary": 30.6, "multiclass": 24.5, "regression": 28.5},
        "source": "docs/championship/global-v2/15_RESOURCE_AND_COST_MODEL.md",
    },
    "h2o_automl_oss": {
        "startup_overhead_s": 50.0,
        "smoke_wall_s": {"binary": 51.7, "multiclass": 50.4, "regression": 50.0},
        "notes": "JVM startup overhead (~50s)",
        "source": "docs/championship/global-v2/15_RESOURCE_AND_COST_MODEL.md",
    },
}

_ENTRANT_REQUIRED_MODULES: dict[str, str | None] = {
    "amde_v7_1_automl": None,
    "flaml_automl": "flaml",
    "lightautoml": "lightautoml",
    "autogluon_tabular": "autogluon.tabular",
    "mljar_supervised": "supervised",
    "h2o_automl_oss": "h2o",
    "fedot_automl": "fedot",
    "tpot2_automl": "tpot",
    "pycaret_core": "pycaret",
    "bluecast_automl": "bluecast",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _module_available(mod_name: str | None) -> bool:
    if mod_name is None:
        return True
    try:
        return importlib.util.find_spec(mod_name) is not None
    except Exception:
        return False


def _read_cpu_freq_mhz() -> float | None:
    try:
        import psutil

        freq = psutil.cpu_freq()
        if freq is not None and freq.current:
            return round(float(freq.current), 1)
    except Exception:
        pass
    return None


def _probe_wsl_runtime() -> dict[str, Any]:
    exe = shutil.which("wsl")
    if not exe:
        return {"wsl_cli_available": False, "detail": "wsl.exe not found on PATH"}
    try:
        proc = subprocess.run(
            [exe, "--status"],
            capture_output=True,
            timeout=4,
            check=False,
        )
        raw = (proc.stdout or proc.stderr or b"").decode("utf-16-le", errors="ignore").strip()
        if not raw:
            raw = (proc.stdout or proc.stderr or b"").decode("utf-8", errors="ignore").strip()
        lines = [ln.strip() for ln in raw.replace("\x00", "").splitlines() if ln.strip()]
        return {
            "wsl_cli_available": True,
            "returncode": int(proc.returncode),
            "status_lines": lines[:8],
        }
    except Exception as exc:
        return {"wsl_cli_available": True, "returncode": None, "detail": f"wsl status error: {exc}"}


def _load_staging_manifest() -> dict[str, dict[str, Any]]:
    candidates = [
        REPO_ROOT / "docs" / "championship" / "global-v2" / "dataset_staging_manifest.json",
        REPO_ROOT / "manifests" / "gc2" / "dataset_staging_manifest.json",
    ]
    for path in candidates:
        if path.is_file():
            doc = json.loads(path.read_text(encoding="utf-8"))
            return {str(d["dataset_id"]): d for d in doc.get("datasets", [])}
    return {}


def _probe_staged_dataset_prep(staging_dir: Path, manifest_index: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if not staging_dir.is_dir():
        return {
            "status": "staging_dir_missing",
            "staging_dir": str(staging_dir),
            "tiers": {},
        }

    preferred = {
        "small": "oml_credit_g",
        "medium": "oml_kr_vs_kp",
        "large": "oml_superconductivity",
    }
    tier_results: dict[str, Any] = {}
    for tier in ("small", "medium", "large"):
        chosen_id = preferred[tier]
        if chosen_id not in manifest_index:
            cand = next((did for did, m in manifest_index.items() if m.get("budget_tier") == tier), None)
            if cand is None:
                tier_results[tier] = {"status": "no_dataset_for_tier"}
                continue
            chosen_id = cand

        meta = manifest_index[chosen_id]
        ds_dir = staging_dir / chosen_id
        data_file = (ds_dir / "data.parquet") if (ds_dir / "data.parquet").is_file() else (ds_dir / "data.csv.gz")
        schema_file = ds_dir / "data_schema.json"
        if not data_file.is_file() or not schema_file.is_file():
            tier_results[tier] = {"status": "missing_files", "dataset_id": chosen_id}
            continue

        t0 = time.perf_counter()
        df = load_dataframe_preserving_dtypes(data_file, schema_file)
        load_s = time.perf_counter() - t0

        target_col = str(meta.get("target_column") or df.columns[-1])
        task_type = str(meta.get("task_type") or "binary")
        category = str(meta.get("category") or "iid_classification")
        split_cfg = meta.get("split_meta") or {}

        t1 = time.perf_counter()
        splits = build_split_indices(
            df,
            target_col=target_col,
            task_type=task_type,
            category=category,
            seed=101,
            split_config=split_cfg,
        )
        split_s = time.perf_counter() - t1

        feat_cols = [c for c in df.columns if c != target_col]
        X_tr = df[feat_cols].iloc[splits["train_idx"]].reset_index(drop=True)
        y_tr = df[target_col].to_numpy()[splits["train_idx"]]

        t2 = time.perf_counter()
        ctx = extract_training_context(
            X_tr,
            y_tr,
            dataset_id=chosen_id,
            task_type=task_type,
            category=category,
            budget_tier=tier,
            stage="stage_a_screening",
        )
        context_s = time.perf_counter() - t2

        tier_results[tier] = {
            "status": "ok",
            "dataset_id": chosen_id,
            "format": data_file.suffix,
            "n_rows": int(len(df)),
            "n_cols": int(df.shape[1]),
            "n_train": int(len(splits["train_idx"])),
            "n_val": int(len(splits["val_idx"])),
            "n_test": int(len(splits["test_idx"])),
            "load_s": round(load_s, 4),
            "split_s": round(split_s, 4),
            "context_extract_s": round(context_s, 4),
            "total_prep_s": round(load_s + split_s + context_s, 4),
            "context_difficulty_score": ctx["context_difficulty_score"],
        }

    total_mean = sum(
        float(v["total_prep_s"]) for v in tier_results.values() if v.get("status") == "ok"
    ) / max(1, sum(1 for v in tier_results.values() if v.get("status") == "ok"))
    return {
        "status": "ok",
        "staging_dir": str(staging_dir),
        "mean_prep_overhead_s": round(total_mean, 4),
        "tiers": tier_results,
    }


def _run_worker_probe(
    *,
    entrant_id: str,
    probe_budget_s: float,
    max_workers: int,
    staging_dir: Path,
) -> dict[str, Any]:
    """Executed inside the isolated child subprocess (--_worker)."""
    t_proc_start = time.perf_counter()
    from amde.arena.gc2.adapters import build_gc2_adapter
    from amde.arena.gc2.registry import measure_peak_rss_mb
    from amde.arena.gc2.statistics import evaluate_gc2_predictions

    ds_id = "oml_credit_g"
    ds_dir = staging_dir / ds_id
    data_file = (ds_dir / "data.parquet") if (ds_dir / "data.parquet").is_file() else (ds_dir / "data.csv.gz")
    schema_file = ds_dir / "data_schema.json"

    t_data0 = time.perf_counter()
    if data_file.is_file() and schema_file.is_file():
        manifest_idx = _load_staging_manifest()
        meta = manifest_idx.get(ds_id, {})
        df = load_dataframe_preserving_dtypes(data_file, schema_file)
        target_col = str(meta.get("target_column") or "class")
        splits = build_split_indices(
            df,
            target_col=target_col,
            task_type="binary",
            category="iid_classification",
            seed=101,
            split_config=meta.get("split_meta") or {},
        )
        feat_cols = [c for c in df.columns if c != target_col]
        X_tr = df[feat_cols].iloc[splits["train_idx"]].reset_index(drop=True)
        y_tr = df[target_col].to_numpy()[splits["train_idx"]]
        X_va = df[feat_cols].iloc[splits["val_idx"]].reset_index(drop=True)
        y_va = df[target_col].to_numpy()[splits["val_idx"]]
        X_te = df[feat_cols].iloc[splits["test_idx"]].reset_index(drop=True)
        y_te = df[target_col].to_numpy()[splits["test_idx"]]
        data_source = f"staged:{ds_id}"
    else:
        from sklearn.datasets import make_classification

        X_syn, y_syn = make_classification(n_samples=300, n_features=12, n_informative=6, random_state=42)
        X_tr, y_tr = X_syn[:180], y_syn[:180]
        X_va, y_va = X_syn[180:240], y_syn[180:240]
        X_te, y_te = X_syn[240:], y_syn[240:]
        data_source = "synthetic_fallback"
    data_load_s = time.perf_counter() - t_data0

    t_fit0 = time.perf_counter()
    adapter = build_gc2_adapter(entrant_id)
    fit_res = adapter.run_task(
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_va,
        y_val=y_va,
        X_test=X_te,
        task_type="binary",
        seed=101,
        time_budget_s=float(probe_budget_s),
        max_evals=5,
        max_workers=int(max_workers),
        budget_protocol="compute_budget",
    )
    fit_wall_s = time.perf_counter() - t_fit0

    skill_score: float | None = None
    roc_auc: float | None = None
    if fit_res.status == "ok" and fit_res.y_test_pred is not None:
        metrics = evaluate_gc2_predictions(
            task_type="binary",
            y_true=y_te,
            y_pred=fit_res.y_test_pred,
            y_proba=fit_res.y_test_proba,
            y_train=y_tr,
            primary_metric="roc_auc",
        )
        skill_score = metrics.get("skill_score")
        roc_auc = metrics.get("roc_auc")

    return {
        "entrant_id": entrant_id,
        "data_source": data_source,
        "status": str(fit_res.status),
        "error": fit_res.error,
        "package_version": (fit_res.metadata or {}).get("package_version"),
        "data_load_s": round(data_load_s, 4),
        "fit_wall_s": round(fit_wall_s, 4),
        "train_time_s": round(float(fit_res.train_time_s), 4),
        "inference_time_s": round(float(fit_res.inference_time_s), 5),
        "child_process_cpu_time_s": (fit_res.metadata or {}).get("cpu_time_s"),
        "child_peak_rss_mb": round(float(fit_res.peak_rss_mb or measure_peak_rss_mb()), 2),
        "eval_trials": int(fit_res.eval_trials),
        "skill_score": skill_score,
        "roc_auc": roc_auc,
        "total_worker_s": round(time.perf_counter() - t_proc_start, 4),
    }


def _probe_adapter_subprocess(
    *,
    entrant_id: str,
    probe_budget_s: float,
    max_workers: int,
    staging_dir: Path,
) -> dict[str, Any]:
    req_mod = _ENTRANT_REQUIRED_MODULES.get(entrant_id)
    baseline = QUALIFIED_LINUX_CONTAINER_BASELINES.get(entrant_id, {})
    if not _module_available(req_mod):
        return {
            "entrant_id": entrant_id,
            "host_installed": False,
            "required_module": req_mod,
            "status": "not_installed_on_windows_host",
            "timed_out": False,
            "wall_clock_s": None,
            "cpu_user_s": None,
            "cpu_sys_s": None,
            "cpu_total_s": None,
            "cpu_utilization_pct": None,
            "peak_rss_mb": None,
            "peak_threads": None,
            "qualified_linux_container_baseline": baseline,
            "note": (
                f"Optional package '{req_mod}' not installed on Windows host; "
                f"using qualified Linux container startup overhead ({baseline.get('startup_overhead_s')}s) "
                "from 15_RESOURCE_AND_COST_MODEL.md."
            ),
        }

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_worker",
        "--entrant",
        entrant_id,
        "--probe-budget-s",
        str(float(probe_budget_s)),
        "--max-workers",
        str(int(max_workers)),
        "--staging-dir",
        str(staging_dir),
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_DIR) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    hard_timeout_s = max(45.0, float(probe_budget_s) * 3.0 + 15.0)
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)

    peak_rss_mb = 0.0
    peak_threads = 1
    cpu_user_s = 0.0
    cpu_sys_s = 0.0
    timed_out = False

    try:
        import psutil

        ps_proc = psutil.Process(proc.pid)
    except Exception:
        ps_proc = None

    while proc.poll() is None:
        elapsed = time.perf_counter() - t0
        if elapsed > hard_timeout_s:
            timed_out = True
            proc.kill()
            break
        if ps_proc is not None:
            try:
                procs = [ps_proc] + ps_proc.children(recursive=True)
                rss_sum = 0.0
                thr_sum = 0
                u_sum = 0.0
                s_sum = 0.0
                for p in procs:
                    try:
                        mi = p.memory_info()
                        rss_bytes = max(getattr(mi, "rss", 0), getattr(mi, "peak_wset", 0))
                        rss_sum += float(rss_bytes) / (1024.0 * 1024.0)
                        thr_sum += int(p.num_threads())
                        ct = p.cpu_times()
                        u_sum += float(ct.user)
                        s_sum += float(ct.system)
                    except Exception:
                        continue
                peak_rss_mb = max(peak_rss_mb, rss_sum)
                peak_threads = max(peak_threads, thr_sum)
                cpu_user_s = max(cpu_user_s, u_sum)
                cpu_sys_s = max(cpu_sys_s, s_sum)
            except Exception:
                pass
        time.sleep(0.15)

    stdout_str, stderr_str = proc.communicate(timeout=5)
    wall_s = time.perf_counter() - t0

    worker_payload: dict[str, Any] = {}
    if stdout_str:
        for line in reversed(stdout_str.strip().splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    worker_payload = json.loads(line)
                    break
                except Exception:
                    pass

    cpu_total_s = cpu_user_s + cpu_sys_s
    if cpu_total_s <= 0.0 and isinstance(worker_payload.get("child_process_cpu_time_s"), (int, float)):
        cpu_total_s = float(worker_payload["child_process_cpu_time_s"])
    if worker_payload.get("child_peak_rss_mb"):
        peak_rss_mb = max(peak_rss_mb, float(worker_payload["child_peak_rss_mb"]))

    cpu_util_pct = (cpu_total_s / wall_s) * 100.0 if wall_s > 0.0 else 0.0
    fit_wall = float(worker_payload.get("fit_wall_s") or wall_s)
    train_s = float(worker_payload.get("train_time_s") or fit_wall)
    non_fit_overhead_s = max(0.0, wall_s - train_s)

    status = "timeout" if timed_out else str(worker_payload.get("status") or ("ok" if proc.returncode == 0 else "failed"))
    return {
        "entrant_id": entrant_id,
        "host_installed": True,
        "required_module": req_mod,
        "status": status,
        "returncode": int(proc.returncode or 0),
        "timed_out": timed_out,
        "data_source": worker_payload.get("data_source"),
        "package_version": worker_payload.get("package_version"),
        "wall_clock_s": round(wall_s, 3),
        "train_time_s": round(train_s, 3),
        "inference_time_s": worker_payload.get("inference_time_s"),
        "non_fit_startup_overhead_s": round(non_fit_overhead_s, 3),
        "cpu_user_s": round(cpu_user_s, 3),
        "cpu_sys_s": round(cpu_sys_s, 3),
        "cpu_total_s": round(cpu_total_s, 3),
        "cpu_utilization_pct": round(cpu_util_pct, 1),
        "cpu_utilization_per_allocated_worker_pct": round(cpu_util_pct / max(1, int(max_workers)), 1),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "peak_threads": int(peak_threads),
        "eval_trials": worker_payload.get("eval_trials"),
        "skill_score": worker_payload.get("skill_score"),
        "roc_auc": worker_payload.get("roc_auc"),
        "error": worker_payload.get("error") or (stderr_str.strip()[:240] if proc.returncode != 0 else None),
        "qualified_linux_container_baseline": baseline,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reports/generated/gc2_one_day_hardware_probe.json"))
    parser.add_argument("--probe-budget-s", type=float, default=12.0)
    parser.add_argument("--skip-adapters", action="store_true")
    parser.add_argument("--staging-dir", type=Path, default=None)
    parser.add_argument("--max-workers", type=int, default=4)
    # Internal worker mode flags
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--entrant", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    eff_staging = args.staging_dir or Path(os.environ.get("GC2_STAGING_DIR") or (Path.home() / "Downloads" / "AMDE_GC2_STAGED_DATA"))

    if args._worker:
        if not args.entrant:
            raise SystemExit("--entrant required with --_worker")
        worker_out = _run_worker_probe(
            entrant_id=args.entrant,
            probe_budget_s=float(args.probe_budget_s),
            max_workers=int(args.max_workers),
            staging_dir=eff_staging,
        )
        print(json.dumps(worker_out))
        return 0 if worker_out.get("status") == "ok" else 1

    t_start = time.perf_counter()
    freq_before = _read_cpu_freq_mhz()
    hw = probe_local_hardware(staging_dir=eff_staging)
    wsl_runtime = _probe_wsl_runtime()

    manifest_idx = _load_staging_manifest()
    dataset_prep_probe = _probe_staged_dataset_prep(eff_staging, manifest_idx)

    adapter_probes: list[dict[str, Any]] = []
    measured_runtimes_for_model: dict[str, Any] = {}
    startup_overheads_s = dict(DEFAULT_STARTUP_OVERHEADS_S)

    if not args.skip_adapters:
        for eid in MAIN_TRACK_ENTRANTS:
            res = _probe_adapter_subprocess(
                entrant_id=eid,
                probe_budget_s=float(args.probe_budget_s),
                max_workers=int(args.max_workers),
                staging_dir=eff_staging,
            )
            adapter_probes.append(res)
            if res.get("host_installed") and res.get("status") == "ok":
                train_t = float(res.get("train_time_s") or args.probe_budget_s)
                util = min(1.0, max(0.15, train_t / max(1.0, float(args.probe_budget_s))))
                measured_runtimes_for_model[eid] = {
                    "utilization": round(util, 4),
                    "probe_wall_s": res["wall_clock_s"],
                    "probe_train_s": train_t,
                }
                if isinstance(res.get("non_fit_startup_overhead_s"), (int, float)):
                    startup_overheads_s[eid] = max(
                        float(DEFAULT_STARTUP_OVERHEADS_S.get(eid, 4.0)),
                        float(res["non_fit_startup_overhead_s"]),
                    )

    freq_after = _read_cpu_freq_mhz()
    freq_delta = round(freq_after - freq_before, 1) if (freq_before is not None and freq_after is not None) else None
    thermal_measurable = bool(hw.get("thermal", {}).get("measurable"))
    thermal_delta: Any = (
        hw.get("thermal", {}).get("sensors")
        if thermal_measurable
        else "not_measurable_on_windows_host"
    )

    installed_probes = [p for p in adapter_probes if p.get("host_installed")]
    installed_ok = [p for p in installed_probes if p.get("status") == "ok"]
    installed_failed = [p for p in installed_probes if p.get("status") != "ok"]
    not_installed = [p for p in adapter_probes if not p.get("host_installed")]

    # Mean staged dataset load/split/context overhead contributes to container/CSV prep overhead
    prep_overhead_s = float(dataset_prep_probe.get("mean_prep_overhead_s") or 0.0)
    effective_spawn_s = max(DEFAULT_CONTAINER_SPAWN_OVERHEAD_S, round(10.0 + prep_overhead_s, 2))

    feasibility = model_24h_feasibility(
        measured_runtimes_s=measured_runtimes_for_model or None,
        startup_overheads_s=startup_overheads_s,
        container_spawn_overhead_s=effective_spawn_s,
        max_concurrent_main_entrants=1,
        gpu_separate_track=True,
        n_mc_samples=1000,
        seed=42,
    )

    wsl_cfg = hw.get("wslconfig", {})
    wsl_matches_target = (
        wsl_cfg.get("memory_gb") == 12.0
        and wsl_cfg.get("processors") == 6
        and wsl_cfg.get("swap_gb") == 4.0
    )

    report = {
        "protocol_version": GC2_ONE_DAY_PROTOCOL_VERSION,
        "generated_utc": _utc_now(),
        "probe_duration_s": round(time.perf_counter() - t_start, 3),
        "probe_budget_s": float(args.probe_budget_s),
        "max_workers_per_entrant": int(args.max_workers),
        "hardware": hw,
        "wsl_runtime": wsl_runtime,
        "wslconfig_matches_12gb_6cpu_4gb_swap": bool(wsl_matches_target),
        "gpu_separate_track_enforced": bool(hw.get("gpu", {}).get("gpu_separate_track", True)),
        "clock_and_thermal": {
            "platform": platform.system(),
            "cpu_freq_mhz_before": freq_before,
            "cpu_freq_mhz_after": freq_after,
            "cpu_freq_delta_mhz": freq_delta,
            "thermal_measurable": thermal_measurable,
            "thermal_delta": thermal_delta,
        },
        "staged_dataset_prep_probe": dataset_prep_probe,
        "adapter_probes": {
            "skipped": bool(args.skip_adapters),
            "n_main_track_checked": len(adapter_probes),
            "installed_count": len(installed_probes),
            "installed_ok_count": len(installed_ok),
            "installed_timeout_or_failure_rate": (
                round(len(installed_failed) / len(installed_probes), 4) if installed_probes else 0.0
            ),
            "not_installed_on_windows_host_count": len(not_installed),
            "qualified_linux_container_baselines": QUALIFIED_LINUX_CONTAINER_BASELINES,
            "results": adapter_probes,
        },
        "feasibility_24h": feasibility,
    }

    out_path = args.out if args.out.is_absolute() else (REPO_ROOT / args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    summary = {
        "out": str(out_path),
        "probe_duration_s": report["probe_duration_s"],
        "cpu": hw.get("cpu"),
        "memory": hw.get("memory"),
        "gpu_devices": hw.get("gpu", {}).get("devices"),
        "wslconfig": {k: wsl_cfg.get(k) for k in ("found", "memory_gb", "processors", "swap_gb")},
        "docker_daemon_available": hw.get("docker", {}).get("daemon_available"),
        "staged_datasets_ready": hw.get("staged_datasets", {}).get("ready"),
        "installed_adapters_ok": [p["entrant_id"] for p in installed_ok],
        "not_installed_adapters": [p["entrant_id"] for p in not_installed],
        "thermal_delta": thermal_delta,
        "feasibility_summary": {
            "feasible_within_24h": feasibility["feasible_within_24h"],
            "clear_winner_p50_p90_h": [
                feasibility["regimes"]["clear_winner"]["p50_hours"],
                feasibility["regimes"]["clear_winner"]["p90_hours"],
            ],
            "moderate_gap_p50_p90_h": [
                feasibility["regimes"]["moderate_gap"]["p50_hours"],
                feasibility["regimes"]["moderate_gap"]["p90_hours"],
            ],
            "ten_way_tie_p50_p90_h": [
                feasibility["regimes"]["ten_way_tie"]["p50_hours"],
                feasibility["regimes"]["ten_way_tie"]["p90_hours"],
            ],
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
