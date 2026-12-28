#!/usr/bin/env python3
"""Runs a benchmark stage (smoke | pilot | full | rerun5) for ONE framework inside the cgroup-limited container."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


def _read_txt(p: str) -> str | None:
    path = Path(p)
    try:
        return path.read_text(encoding="utf-8").strip() if path.is_file() else None
    except OSError:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", required=True)
    ap.add_argument("--stage", choices=["smoke", "pilot", "full", "rerun5"], required=True)
    ap.add_argument("--tasks-json", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--budget-s", type=int, default=60)
    ap.add_argument("--n-jobs", type=int, default=2)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Record container environment & cgroup verification.
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (out_dir / f"pip_freeze_{args.framework}.txt").write_text(freeze, encoding="utf-8")
    env_doc = {
        "framework": args.framework,
        "stage": args.stage,
        "platform": platform.platform(),
        "python": sys.version,
        "cpu_count_os": os.cpu_count(),
        "cgroup_cpu_max": _read_txt("/sys/fs/cgroup/cpu.max"),
        "cgroup_memory_max": _read_txt("/sys/fs/cgroup/memory.max"),
        "cgroup_memory_swap_max": _read_txt("/sys/fs/cgroup/memory.swap.max"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    (out_dir / f"env_{args.framework}.json").write_text(json.dumps(env_doc, indent=2) + "\n", encoding="utf-8")
    print("ENV:", json.dumps(env_doc), flush=True)

    runner = str(Path(__file__).resolve().parent / "run_fold.py")
    jsonl_path = raw_dir / f"{args.framework}_{args.stage}.jsonl"

    jobs: list[tuple[str | None, int, int]] = []
    if args.stage == "smoke":
        for syn in ("binary", "multiclass", "regression"):
            jobs.append((syn, -1, 0))
        budget = min(args.budget_s, 15)
    else:
        doc = json.loads(Path(args.tasks_json).read_text(encoding="utf-8"))
        cls_tasks = doc["selected_tasks"]["classification"]
        reg_tasks = doc["selected_tasks"]["regression"]
        if args.stage == "pilot":
            # 1 binary + 1 multiclass + 2 regression (smallest representative tasks), fold 0 only.
            bin_t = sorted([t for t in cls_tasks if t["n_classes"] == 2], key=lambda t: t["n_rows"])[0]
            mul_t = sorted([t for t in cls_tasks if t["n_classes"] > 2], key=lambda t: t["n_rows"])[0]
            reg_ts = sorted(reg_tasks, key=lambda t: t["n_rows"])[:2]
            for t in (bin_t, mul_t, *reg_ts):
                jobs.append((None, int(t["task_id"]), 0))
            budget = min(args.budget_s, 30)
        elif args.stage == "rerun5":
            bin_ts = sorted([t for t in cls_tasks if t["n_classes"] == 2], key=lambda t: t["n_rows"])[:2]
            mul_t = sorted([t for t in cls_tasks if t["n_classes"] > 2], key=lambda t: t["n_rows"])[0]
            reg_ts = sorted(reg_tasks, key=lambda t: t["n_rows"])[:2]
            for t in (*bin_ts, mul_t, *reg_ts):
                jobs.append((None, int(t["task_id"]), 0))
            budget = args.budget_s
        else:
            for t in (*cls_tasks, *reg_tasks):
                for fold in (0, 1, 2):
                    jobs.append((None, int(t["task_id"]), fold))
            budget = args.budget_s

    done_keys: set[tuple[str, int, int]] = set()
    if jsonl_path.is_file():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rec = json.loads(line)
                    done_keys.add((str(rec.get("kind") if rec.get("task_id") == -1 else ""), int(rec["task_id"]), int(rec["fold_idx"])))
                except Exception:
                    pass

    ok_cnt = 0
    fail_cnt = 0
    for syn, tid, fold in jobs:
        key = (syn or "", tid, fold)
        if key in done_keys:
            print(f"SKIP_DONE {args.framework} syn={syn} tid={tid} fold={fold}", flush=True)
            continue
        out_one = out_dir / "tmp_one.json"
        if out_one.exists():
            out_one.unlink()
        cmd = [
            sys.executable,
            runner,
            "--framework", args.framework,
            "--task-id", str(tid),
            "--fold-idx", str(fold),
            "--budget-s", str(budget),
            "--seed", str(42 + fold),
            "--n-jobs", str(args.n_jobs),
            "--cache-dir", args.cache_dir,
            "--out-json", str(out_one),
            "--grace-s", "30",
        ]
        if syn:
            cmd.extend(["--synthetic", syn])
        proc = subprocess.run(cmd, check=False)
        if out_one.is_file() and out_one.stat().st_size > 0:
            line = out_one.read_text(encoding="utf-8").strip()
            with jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            rec = json.loads(line)
            st = rec.get("status")
            if st == "OK":
                ok_cnt += 1
            else:
                fail_cnt += 1
            pv = rec.get("metrics", {}).get("primary_value")
            ft = rec.get("efficiency", {}).get("fit_time_s")
            rss = rec.get("efficiency", {}).get("peak_rss_mib")
            print(f"RESULT {args.framework} syn={syn} tid={tid} f={fold} status={st} pv={pv} fit={ft}s rss={rss}MiB", flush=True)
        else:
            fail_cnt += 1
            rec = {"framework": args.framework, "task_id": tid, "fold_idx": fold, "status": "WRAPPER_ERR", "rc": proc.returncode}
            with jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
            print(f"RESULT {args.framework} syn={syn} tid={tid} f={fold} status=WRAPPER_ERR rc={proc.returncode}", flush=True)

    print(f"STAGE_DONE framework={args.framework} stage={args.stage} ok={ok_cnt} fail={fail_cnt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
