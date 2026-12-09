"""AMDE Five-Minute Quickstart (Tabular AutoML + Symbolic Discovery + Audit Ledger).

Runs locally on CPU in ~10-20 seconds with zero network access or API keys:
1. Inspects package version & detected hardware profile.
2. Fits `AMDEClassifier` on the scikit-learn Breast Cancer dataset with a
   bounded 10-second CPU budget and persistent SQLite WAL `EventLedger`.
3. Reports held-out test Accuracy, F1, ROC-AUC, Pareto size, and SHA-256 chain status.
4. Runs a deterministic `amde.v6.SE_QDM_Engine` symbolic optimizer discovery trial
   and prints its verified AlgIR update rule and hash.

Run:
    python examples/quickstart.py
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

# Allow running directly from a cloned repo without editable install.
_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import amde  # noqa: E402
from amde import AMDEClassifier, EventLedger, HardwareProfile  # noqa: E402
from amde.v6 import SE_QDM_Engine, build_discovery_tasks  # noqa: E402


def main() -> int:
    print("=" * 72)
    print(f"  AMDE {amde.__version__} — Reproducible 5-Minute Local Quickstart")
    print("=" * 72)

    t_start = time.monotonic()
    hw = HardwareProfile.detect()
    print(
        f"[1/4] Host Hardware: {hw.cpu_physical_cores} physical / {hw.cpu_logical_cores} "
        f"logical CPU cores, {hw.total_ram_mb:.0f} MiB RAM, CUDA={hw.cuda_available}"
    )

    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    print(
        f"[2/4] Dataset: Breast Cancer Wisconsin "
        f"(train={len(X_train)}, test={len(X_test)}, features={X.shape[1]})"
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        ledger_path = Path(tmp_dir) / "amde_quickstart_ledger.sqlite3"
        clf = AMDEClassifier(
            time_budget=10,
            random_state=42,
            use_stacking=True,
            ledger_path=ledger_path,
            verbose=0,
        )
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        proba = clf.predict_proba(X_test)[:, 1]

        acc = float(accuracy_score(y_test, preds))
        f1 = float(f1_score(y_test, preds))
        auc = float(roc_auc_score(y_test, proba))

        with EventLedger(ledger_path) as ledger:
            chain_ok, chain_msg = ledger.verify_chain()
            ledger_sha = clf.ledger_sha256_ or ledger.compute_ledger_sha256()

        bl = clf.budget_ledger_
        print("[3/4] Tabular AutoML Result (AMDEClassifier):")
        print(f"      Test Accuracy = {acc:.4f} | F1 = {f1:.4f} | ROC-AUC = {auc:.4f}")
        print(
            f"      Evaluations   = {bl['evaluations_completed']} completed "
            f"(pareto={len(clf.pareto_frontier_)}, total_wall={bl['total_wallclock_duration_s']:.2f}s)"
        )
        print(
            f"      Audit Ledger  = SHA-256 chain verified={chain_ok} "
            f"({chain_msg}, root={ledger_sha[:12]}...)"
        )

    print("[4/4] Experimental Symbolic Optimizer Discovery (amde.v6 SE-QDM):")
    v6_tasks = build_discovery_tasks()[:2]
    v6_res = SE_QDM_Engine(method_label="quickstart_demo").run(v6_tasks, budget=12, seed=11)
    prog = v6_res["best_program"]
    print(
        f"      Evals={v6_res['evals_consumed']}/12 | Best Fitness={v6_res['best_fitness']:.4f} "
        f"| Best LR={v6_res['best_lr']} | Wall={v6_res['wall_time_s']:.2f}s"
    )
    print(f"      AlgIR SHA-256={prog.structural_hash()[:16]}...")
    print("      Discovered Update Rule:")
    for line in prog.describe().splitlines():
        print(f"        {line}")

    print("-" * 72)
    print(f"DONE in {time.monotonic() - t_start:.2f}s. Re-run with same seed (42 / 11) to reproduce.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
