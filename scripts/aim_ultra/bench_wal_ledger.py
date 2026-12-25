"""Empirical benchmark for WalEventLedger (M1): N = 1,000, 10,000, 50,000.

Reports measured wall time, throughput, p50/p95/p99 append latency, CPU seconds,
RSS, DB/WAL/SHM bytes, SQLite pragmas, streaming verify time, and JSONL export time.
Does NOT fabricate complexity labels — reports empirical scaling ratios directly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys
import tempfile
import time
from typing import Any

import psutil

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from amde.aim_ultra.contracts import AuthorityRole
from amde.aim_ultra.ledger_wal import WalEventLedger


def _pct(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(round((p / 100.0) * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


def run_scale(n_events: int) -> dict[str, Any]:
    proc = psutil.Process()
    dummy_sha = "a" * 64
    with tempfile.TemporaryDirectory(prefix=f"amde_m1_wal_{n_events}_") as tmp:
        tmp_dir = Path(tmp)
        db_path = tmp_dir / "wal_bench.sqlite"
        export_path = tmp_dir / "exported.jsonl"
        with WalEventLedger(db_path) as ledger:
            pragmas = ledger.pragma_status()

            lat_ms: list[float] = []
            cpu0 = time.process_time()
            t0 = time.perf_counter()
            peak_rss_mib = proc.memory_info().rss / (1024.0 ** 2)
            for i in range(1, n_events + 1):
                ts = time.perf_counter()
                ledger.append(
                    "VCFE_V2_CERTIFICATE_ISSUED",
                    {
                        "certificate_id": f"bench_{i:06d}",
                        "case_token": f"tok_{i:06d}",
                        "method": "wal_bench",
                        "artifact_sha256": dummy_sha,
                    },
                    actor_role=AuthorityRole.VERIFIER,
                    event_id=f"b_{i}",
                )
                lat_ms.append((time.perf_counter() - ts) * 1000.0)
                if i % 2000 == 0:
                    cur_rss = proc.memory_info().rss / (1024.0 ** 2)
                    if cur_rss > peak_rss_mib:
                        peak_rss_mib = cur_rss
            wall_s = time.perf_counter() - t0
            cpu_s = time.process_time() - cpu0
            cur_rss = proc.memory_info().rss / (1024.0 ** 2)
            peak_rss_mib = max(peak_rss_mib, cur_rss)

            db_bytes_pre_ckpt = db_path.stat().st_size if db_path.exists() else 0
            wal_path = Path(str(db_path) + "-wal")
            wal_bytes_pre_ckpt = wal_path.stat().st_size if wal_path.exists() else 0

            t_fh = time.perf_counter()
            fh = ledger.fast_head()
            fast_head_ms = (time.perf_counter() - t_fh) * 1000.0

            t_vs = time.perf_counter()
            vs = ledger.verify_chain_streaming()
            verify_stream_s = time.perf_counter() - t_vs

            t_ex = time.perf_counter()
            ex = ledger.export_jsonl(export_path)
            export_s = time.perf_counter() - t_ex

            ledger.checkpoint()
            db_bytes_post_ckpt = db_path.stat().st_size if db_path.exists() else 0

    lat_sorted = sorted(lat_ms)
    return {
        "n_events": n_events,
        "pragmas": pragmas,
        "wall_s": round(wall_s, 4),
        "cpu_s": round(cpu_s, 4),
        "throughput_events_per_s": round(n_events / max(1e-9, wall_s), 2),
        "latency_ms": {
            "mean": round(sum(lat_sorted) / len(lat_sorted), 4),
            "p50": round(_pct(lat_sorted, 50), 4),
            "p95": round(_pct(lat_sorted, 95), 4),
            "p99": round(_pct(lat_sorted, 99), 4),
            "max": round(lat_sorted[-1], 4),
        },
        "peak_rss_sampled_mib": round(peak_rss_mib, 3),
        "fast_head_ms": round(fast_head_ms, 4),
        "verify_stream_s": round(verify_stream_s, 4),
        "verify_valid": vs["valid"] and vs["count"] == n_events and fh["head_seq"] == n_events,
        "export_jsonl_s": round(export_s, 4),
        "export_head_match": ex["head_sha256"] == vs["head_sha256"],
        "db_bytes_pre_ckpt": db_bytes_pre_ckpt,
        "wal_bytes_pre_ckpt": wal_bytes_pre_ckpt,
        "db_bytes_post_ckpt": db_bytes_post_ckpt,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark WalEventLedger at N=1k, 10k, 50k.")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000, 50000])
    args = ap.parse_args()

    results = [run_scale(n) for n in args.sizes]
    ratios: dict[str, float] = {}
    if len(results) >= 2:
        r0 = results[0]
        for rk in results[1:]:
            key = f"ms_per_append_ratio_{rk['n_events']}_vs_{r0['n_events']}"
            ratios[key] = round(rk["latency_ms"]["mean"] / max(1e-9, r0["latency_ms"]["mean"]), 3)
            key_p50 = f"p50_ratio_{rk['n_events']}_vs_{r0['n_events']}"
            ratios[key_p50] = round(rk["latency_ms"]["p50"] / max(1e-9, r0["latency_ms"]["p50"]), 3)

    payload = {
        "schema_version": "4.0.0",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "sys_platform": sys.platform,
        "python_version": sys.version,
        "sqlite_version": __import__("sqlite3").sqlite_version,
        "durability": "WAL + PRAGMA synchronous=FULL + BEGIN IMMEDIATE per event",
        "results": results,
        "empirical_scaling_ratios": ratios,
    }
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(text.encode("utf-8"))
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
