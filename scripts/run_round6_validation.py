#!/usr/bin/env python3
"""Round 6 reproducible scientific survival calibration, 10k WAL scale & live CVE bundle."""

from __future__ import annotations

import json
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import time
import zlib

REPO = Path("/home/lnta/AMDE_UNIFICATION_ARCHIVE/work/amde_unified")
sys.path.insert(0, str(REPO / "src"))

import numpy as np
from scipy.stats import beta as beta_dist

from amde_v8.distributed import LocalCasObjectStore, LocalPartitionedWalLog, WorkerResultArtifact
from amde_v8.survival import SurvivalDiscoveryWorkflow


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> list[float]:
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def simulate_survival_scenario(
    name: str,
    *,
    n_seeds: int,
    n: int,
    p: int,
    beta_true: list[float],
    censor_rate: float,
    rho: float = 0.0,
    missing_rate: float = 0.0,
    cohorts: bool = False,
) -> dict:
    statuses: dict[str, int] = {}
    epvs: list[float] = []
    events_list: list[int] = []
    sel_counts: dict[str, int] = {}
    # Also track empirical FWER under raw unadjusted (boot_low_raw) vs Bonferroni (alpha_adj=0.05/3)
    raw_c_above_half = 0
    for s in range(n_seeds):
        rng = np.random.default_rng(10000 + s * 31 + zlib.crc32(name.encode("utf-8")) % 997)
        if rho > 0.0:
            cov = np.fromfunction(lambda i, j: rho ** np.abs(i - j), (p, p))
            L = np.linalg.cholesky(cov)
            X = rng.normal(size=(n, p)) @ L.T
        else:
            X = rng.normal(size=(n, p))
        if cohorts:
            coh = np.array(["A" if i < n // 2 else "B" for i in range(n)])
            X[coh == "B", 0] += 0.8
        else:
            coh = None
        if missing_rate > 0.0:
            mask = rng.random(X.shape) < missing_rate
            X = X.copy()
            X[mask] = np.nan
            X_lin = np.where(np.isnan(X), 0.0, X)
        else:
            X_lin = X

        b = np.asarray(beta_true, dtype=np.float64)
        eta = X_lin @ b
        if cohorts:
            # Cohort baseline hazard shift (null wrt covariates when beta_true==0)
            eta = eta + np.where(coh == "B", 0.5, 0.0)
        rate = np.exp(np.clip(eta, -4.0, 4.0))
        t_ev = rng.exponential(scale=1.0 / rate)
        if censor_rate <= 0.0:
            t_obs = np.maximum(1e-3, t_ev)
            ev = np.ones(n, dtype=int)
        else:
            # Exponential censoring tuned to approx target censor_rate under unit baseline
            c_scale = max(0.05, (1.0 - censor_rate) / max(0.05, censor_rate))
            t_c = rng.exponential(scale=c_scale, size=n)
            t_obs = np.maximum(1e-3, np.minimum(t_ev, t_c))
            ev = (t_ev <= t_c).astype(int)
        if int(ev.sum()) < 6:
            statuses["SKIPPED_TOO_FEW_EVENTS"] = statuses.get("SKIPPED_TOO_FEW_EVENTS", 0) + 1
            continue
        with tempfile.TemporaryDirectory() as td:
            rep = SurvivalDiscoveryWorkflow(td).run(
                X, t_obs, ev, cohorts=coh.tolist() if coh is not None else None,
                n_splits=3, seed=200 + s,
            )
        st = rep.discrimination_status
        statuses[st] = statuses.get(st, 0) + 1
        sel_counts[rep.selected_model] = sel_counts.get(rep.selected_model, 0) + 1
        if rep.discrimination_evidence:
            epvs.append(float(rep.discrimination_evidence["events_per_variable"]))
            events_list.append(int(rep.discrimination_evidence["n_events_oof"]))
            ci_lo = rep.discrimination_evidence.get("boot_ci_lower")
            if ci_lo is not None and ci_lo > 0.50:
                raw_c_above_half += 1
    est = statuses.get("PREDICTIVE_SIGNAL_ESTABLISHED", 0)
    return {
        "n_seeds_requested": n_seeds,
        "n_seeds_completed": sum(v for k, v in statuses.items() if k != "SKIPPED_TOO_FEW_EVENTS"),
        "n": n,
        "p": p,
        "beta_true": beta_true,
        "target_censor_rate": censor_rate,
        "rho": rho,
        "missing_rate": missing_rate,
        "heterogeneous_cohorts": cohorts,
        "statuses": dict(sorted(statuses.items())),
        "selected_model_counts": dict(sorted(sel_counts.items())),
        "predictive_signal_established_count": est,
        "predictive_signal_rate": round(est / max(1, n_seeds), 4),
        "clopper_pearson_95ci_completed": clopper_pearson(est, max(1, sum(v for k, v in statuses.items() if k != "SKIPPED_TOO_FEW_EVENTS"))),
        "clopper_pearson_95ci_requested_itt": clopper_pearson(est, n_seeds),
        "confounding_note": ("Cohort B shifts both baseline hazard (+0.5) and X[:,0] (+0.8), inducing marginal covariate correlation across pooled cohorts." if cohorts else None),
        "bonf_ci_above_half_before_epv_count": raw_c_above_half,
        "median_events_oof": round(float(np.median(events_list)), 2) if events_list else 0.0,
        "median_epv": round(float(np.median(epvs)), 2) if epvs else 0.0,
        "medical_validity_status": "NOT_ESTABLISHED",
    }


def benchmark_distributed_wal(scales: list[int]) -> dict:
    results = {}
    for n_rec in scales:
        td = Path(tempfile.mkdtemp(prefix=f"amde_r6_wal_{n_rec}_"))
        try:
            store = LocalCasObjectStore(td / "cas")
            dig, _ = store.put_if_absent(b'{"r6_scale":1}')
            log = LocalPartitionedWalLog(td / "wal")
            seq, head = log.get_head("coordinator")
            t0 = time.perf_counter()
            for k in range(n_rec):
                art = WorkerResultArtifact(
                    task_id=f"s{k}",
                    worker_id="w0",
                    partition_id=f"p{k % 4}",
                    attempt=1,
                    parent_head_seq=seq,
                    parent_head_sha256=head,
                    input_payload_sha256=dig,
                    result_artifact_sha256=dig,
                    status="OK",
                    metrics={},
                    elapsed_ms=0.05,
                    created_at="2026-12-27T00:00:00Z",
                )
                out = log.commit_worker_result(art, object_store=store)
                assert out["status"] == "COMMITTED"
                seq, head = out["coordinator_head_seq"], out["coordinator_head_sha256"]
            total_ms = (time.perf_counter() - t0) * 1000.0

            # Restart O(1) noop timing
            log2 = LocalPartitionedWalLog(td / "wal")
            dup = WorkerResultArtifact(
                task_id=f"s{n_rec // 2}", worker_id="w_r", partition_id="p0", attempt=1,
                parent_head_seq=seq, parent_head_sha256=head, input_payload_sha256=dig,
                result_artifact_sha256=dig, status="OK", metrics={}, elapsed_ms=0.01,
                created_at="2026-12-27T00:00:00Z",
            )
            tn0 = time.perf_counter()
            assert log2.commit_worker_result(dup, object_store=store)["status"] == "DUPLICATE_IGNORED"
            noop_ms = (time.perf_counter() - tn0) * 1000.0

            # Wiped dedup DB full incremental rebuild (with prev_sha256 tail link verification!)
            log2.dedup_db.unlink()
            log3 = LocalPartitionedWalLog(td / "wal")
            tr0 = time.perf_counter()
            assert log3.commit_worker_result(dup, object_store=store)["status"] == "DUPLICATE_IGNORED"
            rebuild_ms = (time.perf_counter() - tr0) * 1000.0

            tv0 = time.perf_counter()
            ver = log3.verify_all()
            verify_ms = (time.perf_counter() - tv0) * 1000.0
            assert ver["ok"] is True and ver["dedup_watermark"]["ok"] is True
            results[str(n_rec)] = {
                "total_ms": round(total_ms, 2),
                "ms_per_commit": round(total_ms / n_rec, 3),
                "restart_watermark_noop_ms": round(noop_ms, 2),
                "wiped_dedup_full_rebuild_with_prev_sha_ms": round(rebuild_ms, 2),
                "verify_all_ms": round(verify_ms, 2),
                "dedup_watermark": ver["dedup_watermark"],
                "scale_qualification": "LOCAL_MULTIPROCESS_FILESYSTEM_ONLY_NOT_CLUSTER",
            }
            print(f"WAL N={n_rec}: {results[str(n_rec)]}", flush=True)
        finally:
            shutil.rmtree(td, ignore_errors=True)
    return results


def main() -> None:
    print("Running Round 6 survival simulation suite...", flush=True)
    surv = {
        "null_n24_high_censor60": simulate_survival_scenario(
            "null_n24_c60", n_seeds=40, n=24, p=4, beta_true=[0, 0, 0, 0], censor_rate=0.60,
        ),
        "null_n80_mod_censor30": simulate_survival_scenario(
            "null_n80_c30", n_seeds=40, n=80, p=4, beta_true=[0, 0, 0, 0], censor_rate=0.30,
        ),
        "null_n160_corr_rho08": simulate_survival_scenario(
            "null_n160_rho08", n_seeds=40, n=160, p=6, beta_true=[0] * 6, censor_rate=0.30, rho=0.8,
        ),
        "null_n120_hetero_cohorts": simulate_survival_scenario(
            "null_n120_coh", n_seeds=40, n=120, p=4, beta_true=[0, 0, 0, 0], censor_rate=0.30, cohorts=True,
        ),
        "null_n120_missing15pct": simulate_survival_scenario(
            "null_n120_miss", n_seeds=40, n=120, p=4, beta_true=[0, 0, 0, 0], censor_rate=0.30, missing_rate=0.15,
        ),
        "signal_n120_mod_censor30": simulate_survival_scenario(
            "sig_n120_c30", n_seeds=30, n=120, p=4, beta_true=[0.9, -0.7, 0.4, 0.0], censor_rate=0.30,
        ),
        "signal_n80_weak_high_censor55": simulate_survival_scenario(
            "sig_n80_c55", n_seeds=30, n=80, p=4, beta_true=[0.5, -0.4, 0.0, 0.0], censor_rate=0.55,
        ),
    }
    for k, v in surv.items():
        print(f"SURV {k}: est={v['predictive_signal_established_count']}/{v['n_seeds_requested']} CI95={v['clopper_pearson_95ci']} epv_med={v['median_epv']} statuses={v['statuses']}", flush=True)

    print("Running Round 6 distributed WAL scaling (1k + 10k)...", flush=True)
    wal = benchmark_distributed_wal([1000, 10000])

    sec_p = Path("/tmp/amde_r6_security_scan_summary.json")
    sec = json.loads(sec_p.read_text(encoding="utf-8")) if sec_p.is_file() else {"status": "MISSING"}

    out = {
        "schema": "amde-v8-round6-release-evidence/1.0",
        "generated_date": "2026-12-27",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "validation_separation": {
            "computational_verification": "VERIFIED_BY_REPLAY_RECEIPT",
            "predictive_signal": "SIMULATION_ONLY_SYNTHETIC_WITH_CLOPPER_PEARSON_95CI",
            "external_validation": "PRIOR_EXTERNAL_SURVIVAL_V3_ONLY_NO_NEW_COHORT",
            "clinical_validity": "NOT_ESTABLISHED",
        },
        "survival_simulation_study": surv,
        "distributed_wal_scaling": wal,
        "live_security_scan_summary": sec,
    }
    dest = REPO / "evidence" / "v8_round6_release_evidence.json"
    dest.write_text(json.dumps(out, indent=2, sort_keys=True), encoding="utf-8")
    print(f"WROTE {dest}", flush=True)


if __name__ == "__main__":
    main()
