"""Complete CLI entry point for AMDE V8 Productized Discovery Engine (U3-U6 + Phase W).

Subcommands:
  info | doctor | unified-status | capabilities | task-plan | primitives | compute-plan |
  sdk-validate | profile | modality | task-inspect | plan | explain | route |
  domain | world-model | voi | evolution | failure-frontier | kaggle |
  replay | evidence | benchmark-audit | slice1 | slice2 | slice3

Zero eager heavy-ML imports at CLI startup (`PR-010`). Supports JSON (default) and `--human` output.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence

from amde_v75 import AIM_ULTRA_GA_COMMIT, AIM_ULTRA_GA_TAG, NUMERIC_CONTRACT_VERSION
from amde_v75.core import SecurityBoundaryError, ValidationError
from amde_v8 import V75_BASE_TAG, V8_SLICE_STATUS, __version__

DEFAULT_AGKTI = Path(__file__).resolve().parents[2] / "vendor" / "agkti_eng_pkg_v1.1.0"


def _emit(payload: Any, *, human: bool = False) -> None:
    if not human:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return
    if isinstance(payload, dict):
        for k, v in payload.items():
            if isinstance(v, (dict, list)):
                print(f"{k}: {json.dumps(v, sort_keys=True)}")
            else:
                print(f"{k}: {v}")
    elif isinstance(payload, list):
        for item in payload:
            print(f"- {json.dumps(item, sort_keys=True)}")
    else:
        print(str(payload))


def _add_human(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    p.add_argument("--human", action="store_true", help="Print compact human-readable output instead of JSON")
    return p


def _load_json_arg(raw: str) -> Any:
    try:
        if raw.startswith("@"):
            p = Path(raw[1:])
            if not p.is_file():
                raise FileNotFoundError(f"JSON input file not found: {p}")
            return json.loads(p.read_text(encoding="utf-8"))
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValidationError(f"Invalid JSON input ({exc.msg} at line {exc.lineno}, col {exc.colno}). Pass valid JSON or @path/to/file.json.") from exc


def _load_csv_dataset(csv_path: Path, target_col: str, task: str) -> tuple[list[list[float]], list[Any], list[str]]:
    import csv
    import math

    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValidationError(f"CSV file has no header row: {csv_path}")
        if target_col not in reader.fieldnames:
            raise ValidationError(f"Target column {target_col!r} not found; available columns: {list(reader.fieldnames)}")
        feature_cols = [c for c in reader.fieldnames if c != target_col]
        if not feature_cols:
            raise ValidationError("CSV must contain at least one feature column besides target")
        X_rows: list[list[float]] = []
        y_vals: list[Any] = []
        for row_idx, row in enumerate(reader, start=2):
            raw_t = row.get(target_col)
            if raw_t is None or raw_t == "":
                raise ValidationError(f"Missing target value at CSV line {row_idx}")
            feats: list[float] = []
            for col in feature_cols:
                raw_v = row.get(col)
                if raw_v is None or raw_v == "":
                    raise ValidationError(f"Missing numeric feature {col!r} at CSV line {row_idx}; impute or clean input first")
                try:
                    fv = float(raw_v)
                except ValueError as exc:
                    raise ValidationError(f"Non-numeric feature {col!r}={raw_v!r} at CSV line {row_idx}") from exc
                if not math.isfinite(fv):
                    raise ValidationError(f"Non-finite feature {col!r}={raw_v!r} at CSV line {row_idx}")
                feats.append(fv)
            X_rows.append(feats)
            if task == "regression":
                try:
                    yv = float(raw_t)
                except ValueError as exc:
                    raise ValidationError(f"Non-numeric regression target {raw_t!r} at CSV line {row_idx}") from exc
                if not math.isfinite(yv):
                    raise ValidationError(f"Non-finite regression target {raw_t!r} at CSV line {row_idx}")
                y_vals.append(yv)
            else:
                try:
                    iv = int(raw_t)
                    y_vals.append(iv)
                except ValueError:
                    y_vals.append(raw_t.strip())
    if len(X_rows) < 8:
        raise ValidationError(f"CSV must have >= 8 data rows for grouped CV, got {len(X_rows)}")
    return X_rows, y_vals, feature_cols


def _parse_categorical_indices(raw: str) -> tuple[int, ...]:
    if not isinstance(raw, str) or not raw.strip():
        raise ValidationError("--categorical-indices must be a non-empty comma-separated list of non-negative integers")
    out: list[int] = []
    seen: set[int] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok or not tok.isascii() or not tok.isdigit():
            raise ValidationError(
                f"Invalid index {part!r} in --categorical-indices; expected unique non-negative ASCII integers (no bools/floats/empty tokens)"
            )
        idx = int(tok)
        if idx in seen:
            raise ValidationError(f"Duplicate index {idx} in --categorical-indices")
        seen.add(idx)
        out.append(idx)
    return tuple(out)


def _parse_categorical_kinds(raw: str) -> dict[int, str]:
    valid_kinds = ("nominal", "ordinal", "binary")
    if not isinstance(raw, str) or not raw.strip():
        raise ValidationError("--categorical-kinds must be a non-empty comma-separated list of idx:kind pairs (e.g. 0:nominal,2:ordinal)")
    out: dict[int, str] = {}
    for part in raw.split(","):
        tok = part.strip()
        if not tok or tok.count(":") != 1:
            raise ValidationError(
                f"Invalid entry {part!r} in --categorical-kinds; expected idx:kind (e.g. 0:nominal,2:ordinal)"
            )
        idx_s, kind_s = (s.strip() for s in tok.split(":", 1))
        if not idx_s or not idx_s.isascii() or not idx_s.isdigit():
            raise ValidationError(f"Invalid column index {idx_s!r} in --categorical-kinds; expected non-negative ASCII integer")
        idx = int(idx_s)
        if idx in out:
            raise ValidationError(f"Duplicate column index {idx} in --categorical-kinds")
        kind = kind_s.lower()
        if kind not in valid_kinds:
            raise ValidationError(f"Unsupported categorical kind {kind_s!r} at index {idx}; allowed={valid_kinds}")
        out[idx] = kind
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="amde-v8", description="AMDE V8 Autonomous ML Discovery Engine CLI")
    sub = parser.add_subparsers(dest="group", required=True)

    # U6: info & doctor & profile & modality & operational commands
    info_p = _add_human(sub.add_parser("info", help="Show AMDE V8 version, capability statuses, AGKTI pin, and resource contract"))
    info_p.add_argument("--agkti", type=Path, default=DEFAULT_AGKTI)
    doc_p = _add_human(sub.add_parser("doctor", help="Run zero-heavy-ML environment, native core, AGKTI, and AIM ULTRA GA diagnostics"))
    doc_p.add_argument("--agkti", type=Path, default=DEFAULT_AGKTI)
    disc_p = _add_human(sub.add_parser("discover", help="Run end-to-end verified tabular discovery on a user CSV file"))
    disc_p.add_argument("--csv", type=Path, required=True, help="Input CSV path (numeric feature columns + target)")
    disc_p.add_argument("--target", required=True, help="Target column name")
    disc_p.add_argument("--task", choices=("classification", "regression"), required=True)
    disc_p.add_argument("--out", type=Path, required=True, help="Output workspace directory for CAS, ledger, and report")
    disc_p.add_argument("--engine", choices=("pipeline", "adaptive"), default="pipeline")
    disc_p.add_argument("--run-id", default="cli-discover")
    disc_p.add_argument("--budget", type=int, default=4)
    disc_p.add_argument("--cv-folds", type=int, default=3)
    disc_p.add_argument("--seed", type=int, default=42)
    disc_p.add_argument("--execution-profile", choices=("governed_deterministic", "extreme_performance"), default=None)
    disc_p.add_argument("--pruning-policy", choices=("conservative", "delayed", "disabled"), default=None)
    disc_p.add_argument("--time-budget-s", type=float, default=15.0)
    disc_p.add_argument("--n-jobs", type=int, default=None)
    disc_p.add_argument("--include-optional-gbdt", action="store_true", default=None)
    disc_p.add_argument("--enable-feature-evolution", action="store_true", default=None)
    disc_p.add_argument("--enable-stacking", action="store_true", default=None)
    disc_p.add_argument(
        "--categorical-indices",
        default=None,
        help="Comma-separated non-negative column indices (e.g. 0,2); adaptive engine only",
    )
    disc_p.add_argument(
        "--categorical-kinds",
        default=None,
        help="Comma-separated idx:kind pairs (nominal|ordinal|binary, e.g. 0:nominal,2:ordinal); adaptive engine only",
    )
    disc_p.add_argument("--agkti", type=Path, default=DEFAULT_AGKTI)
    _add_human(sub.add_parser("distributed-status", help="List local and optional external distributed backend status"))
    us_p = _add_human(sub.add_parser("unified-status", help="Show unified status across AMDE 7.1.1, AIM ULTRA GA, V7.5, and V8"))
    us_p.add_argument("--agkti", type=Path, default=DEFAULT_AGKTI)
    us_p.add_argument("--git-dir", type=Path, default=None)

    cap_p = _add_human(sub.add_parser("capabilities", help="Query canonical CapabilityRegistry (zero eager heavy ML)"))
    cap_p.add_argument("--task", default=None)
    cap_p.add_argument("--modality", default=None)
    cap_p.add_argument("--profile", choices=("classic", "aim", "full"), default="full")
    cap_p.add_argument("--qualified-only", action="store_true")

    tp_p = _add_human(sub.add_parser("task-plan", help="Run Universal Task Intelligence planner"))
    tp_p.add_argument("--task-id", default="cli-task")
    tp_p.add_argument("--modality", default="tabular")
    tp_p.add_argument("--hint", default=None)
    tp_p.add_argument("--budget-s", type=float, default=30.0)

    pr_p = _add_human(sub.add_parser("primitives", help="List or compose verified computational primitives"))
    pr_p.add_argument("--compose", default=None, help="Optional comma-separated primitive IDs to compose & simplify")

    cp_p = _add_human(sub.add_parser("compute-plan", help="Generate truthful adaptive compute & OS enforcement plan"))
    cp_p.add_argument("--allow-gpu", action="store_true")
    cp_p.add_argument("--require-hard-limit", action="store_true")
    cp_p.add_argument("--threads", type=int, default=None)

    sv_p = _add_human(sub.add_parser("sdk-validate", help="Validate an external Algorithm/Modality SDK manifest JSON"))
    sv_p.add_argument("--spec", required=True, help="JSON dict or @path/to/manifest.json")

    prof_p = sub.add_parser("profile", help="Inspect AMDE three-profile distributions (classic, aim, full)")
    prof_sub = prof_p.add_subparsers(dest="cmd", required=True)
    _add_human(prof_sub.add_parser("list"))
    prof_ins = _add_human(prof_sub.add_parser("inspect"))
    prof_ins.add_argument("--name", choices=("classic", "aim", "full"), default="full")

    mod_p = sub.add_parser("modality", help="Universal N-D data contract & modality validation")
    mod_sub = mod_p.add_subparsers(dest="cmd", required=True)
    _add_human(mod_sub.add_parser("list"))
    mod_val = _add_human(mod_sub.add_parser("validate"))
    mod_val.add_argument("--spec", required=True, help="JSON dict or @path/to/contract.json")

    ti_p = _add_human(sub.add_parser("task-inspect", help="Inspect a task/dataset specification JSON"))
    ti_p.add_argument("--spec", required=True)

    pl_p = _add_human(sub.add_parser("plan", help="Plan candidate experiments without running them"))
    pl_p.add_argument("--task", choices=("classification", "regression"), default="classification")
    pl_p.add_argument("--budget", type=int, default=4)
    pl_p.add_argument("--dry-run", action="store_true")

    ex_p = _add_human(sub.add_parser("explain", help="Explain optimizer routing or capability boundaries"))
    ex_p.add_argument("--topic", choices=("router", "profiles", "voi", "memory", "secs"), default="router")

    rt_p = _add_human(sub.add_parser("route", help="Run RegimeAwareOptimizerRouter on geometry + workload metadata"))
    rt_p.add_argument("--geometry", default=None, help="JSON dict or @path/to/geometry.json")
    rt_p.add_argument("--full-batch", action="store_true", default=True)
    rt_p.add_argument("--minibatch", action="store_true")
    rt_p.add_argument("--dim", type=int, default=10)
    rt_p.add_argument("--samples", type=int, default=100)
    rt_p.add_argument("--budget-ms", type=float, default=200.0)
    rt_p.add_argument("--nonfinite-risk", action="store_true")

    ff_p = sub.add_parser("failure-frontier", help="Structured failure frontier & anti-cycling memory")
    ff_sub = ff_p.add_subparsers(dest="cmd", required=True)
    ff_list = _add_human(ff_sub.add_parser("list"))
    ff_list.add_argument("--store", type=Path, default=None)
    ff_chk = _add_human(ff_sub.add_parser("check"))
    ff_chk.add_argument("--statement", required=True)
    ff_chk.add_argument("--conditions", default="default")
    ff_chk.add_argument("--store", type=Path, default=None)

    kg_p = sub.add_parser("kaggle", help="Lawful competition-readiness checklist & submission validator")
    kg_sub = kg_p.add_subparsers(dest="cmd", required=True)
    _add_human(kg_sub.add_parser("checklist"))
    kg_val = _add_human(kg_sub.add_parser("validate-submission"))
    kg_val.add_argument("--file", type=Path, required=True)
    kg_val.add_argument("--id-col", required=True)
    kg_val.add_argument("--pred-cols", required=True, help="Comma-separated prediction columns")
    kg_val.add_argument("--expected-rows", type=int, default=None)
    kg_val.add_argument("--min-val", type=float, default=None)
    kg_val.add_argument("--max-val", type=float, default=None)

    rp_p = _add_human(sub.add_parser("replay", help="Replay & verify a discovery bundle or World Model / WalEventLedger workspace"))
    rp_p.add_argument("--ws", type=Path, required=True)
    rp_p.add_argument("--bundle", default=None, help="Optional report_artifact_sha256 to verify CAS plan/report/WAL/receipt")

    ev_p = _add_human(sub.add_parser("evidence", help="Verify pinned AGKTI package and Domain Pack hashes"))
    ev_p.add_argument("--agkti", type=Path, default=DEFAULT_AGKTI)

    ba_p = _add_human(sub.add_parser("benchmark-audit", help="Audit committed benchmark/acceptance JSON summaries"))
    ba_p.add_argument("--evidence-dir", type=Path, default=Path(__file__).resolve().parents[2] / "evidence")

    # Phase W: domain packs
    dom = sub.add_parser("domain", help="Domain Pack registry & validation")
    dom_sub = dom.add_subparsers(dest="cmd", required=True)
    _add_human(dom_sub.add_parser("list", help="List available Domain Packs"))
    dom_val = _add_human(dom_sub.add_parser("validate", help="Validate all Domain Pack manifests"))
    dom_val.add_argument("--packs-dir", type=Path, default=None)
    dom_desc = _add_human(dom_sub.add_parser("describe", help="Describe a specific Domain Pack"))
    dom_desc.add_argument("--id", required=True)

    # U3: world-model (backed by canonical WalEventLedger via WorldModelEngine)
    wm_p = sub.add_parser("world-model", help="Temporal, replayable World Model operations")
    wm_sub = wm_p.add_subparsers(dest="cmd", required=True)
    p = _add_human(wm_sub.add_parser("create-entity"))
    p.add_argument("--ws", type=Path, required=True)
    p.add_argument("--id", required=True)
    p.add_argument("--type", required=True)
    p.add_argument("--attrs", default="{}")
    p.add_argument("--provenance", required=True)
    p.add_argument("--state", default="PROPOSED")

    p = _add_human(wm_sub.add_parser("entities"))
    p.add_argument("--ws", type=Path, required=True)
    p.add_argument("--type", default=None)
    p.add_argument("--state", default=None)

    p = _add_human(wm_sub.add_parser("add-relation"))
    p.add_argument("--ws", type=Path, required=True)
    p.add_argument("--src", required=True)
    p.add_argument("--rel", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--evidence", required=True, help="Comma-separated evidence refs")
    p.add_argument("--provenance", required=True)

    p = _add_human(wm_sub.add_parser("relations"))
    p.add_argument("--ws", type=Path, required=True)
    p.add_argument("--src", default=None)
    p.add_argument("--dst", default=None)

    p = _add_human(wm_sub.add_parser("transition"))
    p.add_argument("--ws", type=Path, required=True)
    p.add_argument("--id", required=True)
    p.add_argument("--to", required=True)
    p.add_argument("--provenance", required=True)

    p = _add_human(wm_sub.add_parser("observe"))
    p.add_argument("--ws", type=Path, required=True)
    p.add_argument("--id", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--provenance", required=True)

    p = _add_human(wm_sub.add_parser("contradict"))
    p.add_argument("--ws", type=Path, required=True)
    p.add_argument("--id", required=True)
    p.add_argument("--claim", required=True)
    p.add_argument("--evidence", required=True)
    p.add_argument("--provenance", required=True)

    for nm in ("snapshot", "replay", "verify", "trace"):
        p = _add_human(wm_sub.add_parser(nm))
        p.add_argument("--ws", type=Path, required=True)
        if nm == "snapshot":
            p.add_argument("--label", default="cli_snapshot")
        if nm == "trace":
            p.add_argument("--id", required=True)

    # U4: voi
    voi_p = sub.add_parser("voi", help="Value of Information scoring, ranking, calibration, and replay evaluation")
    voi_sub = voi_p.add_subparsers(dest="cmd", required=True)
    for nm in ("score", "rank", "select", "evaluate"):
        p = _add_human(voi_sub.add_parser(nm))
        p.add_argument("--candidates", required=True, help="JSON list or @path/to/candidates.json")
        if nm in ("select", "evaluate"):
            p.add_argument("--budget-ms", type=float, required=True)
        if nm == "select":
            p.add_argument("--min-utility", type=float, default=0.0)
        if nm == "evaluate":
            p.add_argument("--realized", required=True, help="JSON dict or @path/to/realized.json")
            p.add_argument("--seed", type=int, default=42)
    p = _add_human(voi_sub.add_parser("calibrate"))
    p.add_argument("--probs", required=True, help="JSON list of floats")
    p.add_argument("--outcomes", required=True, help="JSON list of 0/1 ints")
    p.add_argument("--baseline-brier", type=float, default=None)

    # U5: evolution (proposal-only, fail-closed)
    evo_p = sub.add_parser("evolution", help="Controlled Self-Evolution proposals (proposal-only, fail-closed)")
    evo_sub = evo_p.add_subparsers(dest="cmd", required=True)
    p = _add_human(evo_sub.add_parser("propose"))
    p.add_argument("--ws", type=Path, required=True)
    p.add_argument("--id", required=True)
    p.add_argument("--bottleneck", required=True)
    p.add_argument("--hypothesis", required=True)
    p.add_argument("--targets", required=True, help="Comma-separated repo-relative paths")
    p.add_argument("--baseline", default="{}")
    p.add_argument("--candidate", default="{}")
    p.add_argument("--rollback", required=True)
    p.add_argument("--verified", action="store_true")
    p.add_argument("--regression", action="store_true")

    p = _add_human(evo_sub.add_parser("list"))
    p.add_argument("--ws", type=Path, required=True)

    for nm in ("inspect", "verify-gate", "approve", "reject"):
        p = _add_human(evo_sub.add_parser(nm))
        p.add_argument("--ws", type=Path, required=True)
        p.add_argument("--sha", required=True, help="Proposal CAS SHA-256")
        if nm == "verify-gate":
            p.add_argument("--human-approved", action="store_true")
        if nm in ("approve", "reject"):
            p.add_argument("--note", default="")

    # Slices 1-3 (preserved verbatim)
    s1 = sub.add_parser("slice1", help="V8 Slice 1 end-to-end Discovery Pipeline")
    s1_sub = s1.add_subparsers(dest="cmd", required=True)
    s1_run = _add_human(s1_sub.add_parser("run"))
    s1_run.add_argument("--out", type=Path, required=True)
    s1_run.add_argument("--agkti", type=Path, default=DEFAULT_AGKTI)
    s1_run.add_argument("--run-id", default="v8-slice1-cli")
    s1_run.add_argument("--budget", type=int, default=4)

    s2 = sub.add_parser("slice2", help="V8 Slice 2 Algorithm Discovery")
    s2_sub = s2.add_subparsers(dest="cmd", required=True)
    s2_run = _add_human(s2_sub.add_parser("run"))
    s2_run.add_argument("--out", type=Path, required=True)
    s2_run.add_argument("--agkti", type=Path, default=DEFAULT_AGKTI)
    s2_run.add_argument("--run-id", default="v8-slice2-cli")
    s2_run.add_argument("--budget", type=int, default=18)

    s3 = sub.add_parser("slice3", help="V8 Slice 3 Scientific Discovery Engine")
    s3_sub = s3.add_subparsers(dest="cmd", required=True)
    s3_run = _add_human(s3_sub.add_parser("run"))
    s3_run.add_argument("--out", type=Path, required=True)
    s3_run.add_argument("--agkti", type=Path, default=DEFAULT_AGKTI)
    s3_run.add_argument("--run-id", default="v8-slice3-cli")
    s3_run.add_argument("--seeds", type=int, default=10)
    s3_run.add_argument("--seed-start", type=int, default=2000)
    _add_human(s3_sub.add_parser("hypotheses")).add_argument("--ws", type=Path, required=True)
    _add_human(s3_sub.add_parser("discoveries")).add_argument("--ws", type=Path, required=True)
    s3_rep = _add_human(s3_sub.add_parser("report"))
    s3_rep.add_argument("--ws", type=Path, required=True)
    s3_rep.add_argument("--out", type=Path, required=True)

    anmc_p = sub.add_parser("anmc", help="Inspect ANMC specialist core status and security diagnostics")
    anmc_sub = anmc_p.add_subparsers(dest="cmd", required=True)
    _add_human(anmc_sub.add_parser("status"))
    anmc_doc = _add_human(anmc_sub.add_parser("doctor"))
    _weights_env = os.environ.get("AMDE_WEIGHTS_DIR", "").strip()
    _default_weights_dir = Path(_weights_env) if _weights_env else (Path.home() / ".cache" / "amde" / "weights")
    anmc_doc.add_argument("--weights-dir", type=Path, default=_default_weights_dir)

    tel_p = sub.add_parser("telemetry", help="Summarize local ANMC execution ledger (zero network upload)")
    tel_sub = tel_p.add_subparsers(dest="cmd", required=True)
    tel_sum = _add_human(tel_sub.add_parser("summary"))
    tel_sum.add_argument("--ledger", type=Path, default=Path("evidence/anmc_execution_ledger.jsonl"))

    args = parser.parse_args(argv)
    human = bool(getattr(args, "human", False))

    try:
        if args.group == "info":
            from amde_v75.resources import ResourceControllerV2

            pin_path = args.agkti.parent / "AGKTI_PIN.json"
            agkti_pin = json.loads(pin_path.read_text(encoding="utf-8")) if pin_path.is_file() else None
            _emit(
                {
                    "version": __version__,
                    "v75_base_tag": V75_BASE_TAG,
                    "numeric_contract": NUMERIC_CONTRACT_VERSION,
                    "aim_ultra_ga_tag": AIM_ULTRA_GA_TAG,
                    "aim_ultra_ga_commit": AIM_ULTRA_GA_COMMIT,
                    "slices": V8_SLICE_STATUS,
                    "profiles": ["classic", "aim", "full"],
                    "agkti_pin": agkti_pin,
                    "agkti_note": None if agkti_pin is not None else "Optional AGKTI knowledge pack not bundled in wheel; pass --agkti <path> when available.",
                    "heavy_ml_loaded": any(m in sys.modules for m in ("numpy", "sklearn", "torch", "lightgbm")),
                    "memory": ResourceControllerV2().verify_enforcement().to_dict(),
                },
                human=human,
            )
            return 0

        if args.group == "doctor":
            import platform
            import sqlite3
            from amde_v75.adapters.aim_ultra_ga import AimUltraGaAdapter
            from amde_v75.compute import load_verified_native_core
            from amde_v75.knowledge import AgktiKnowledgeClient
            from amde_v75.resources import ResourceControllerV2
            from amde_v8.profiles import inspect_profile

            nat = load_verified_native_core()
            agkti_ok, agkti_sha = False, None
            agkti_dir: Path = args.agkti
            if agkti_dir.is_dir():
                try:
                    kc = AgktiKnowledgeClient(agkti_dir)
                    agkti_ok, agkti_sha = True, kc.manifest.get("package_sha256")
                except Exception:
                    agkti_ok = False
            au = AimUltraGaAdapter().verify_ga_anchor()
            notes: dict[str, str] = {}
            if nat is None:
                notes["native_core"] = "Optional native Rust core absent; pure-Python v75-fp64-exact-v1 fallback active."
            if not agkti_ok:
                notes["agkti"] = f"Optional AGKTI package not found/verified at {agkti_dir}; pass --agkti <path> if using a repo checkout."
            if not au.ok:
                notes["aim_ultra_ga"] = "AIM ULTRA GA git anchor verification requires a full git repository checkout (normal for wheel-only installs)."
            _emit(
                {
                    "version": __version__,
                    "python": platform.python_version(),
                    "platform": platform.platform(),
                    "sqlite": sqlite3.sqlite_version,
                    "native_core_loaded": nat is not None,
                    "native_contract": nat.egraph_contract_version() if nat is not None else "python_reference",
                    "agkti_package_verified": agkti_ok,
                    "agkti_package_sha256": agkti_sha,
                    "aim_ultra_ga_verified": au.ok,
                    "profiles_importable": {p: inspect_profile(p)["all_core_modules_importable"] for p in ("classic", "aim", "full")},
                    "memory": ResourceControllerV2().verify_enforcement().to_dict(),
                    "heavy_ml_loaded": any(m in sys.modules for m in ("numpy", "sklearn", "torch", "lightgbm")),
                    "notes": notes,
                },
                human=human,
            )
            return 0

        if args.group == "discover":
            if args.engine == "pipeline":
                adaptive_only = [
                    flag
                    for flag, val in (
                        ("--execution-profile", args.execution_profile),
                        ("--pruning-policy", args.pruning_policy),
                        ("--n-jobs", args.n_jobs),
                        ("--include-optional-gbdt", args.include_optional_gbdt),
                        ("--enable-feature-evolution", args.enable_feature_evolution),
                        ("--enable-stacking", args.enable_stacking),
                        ("--categorical-indices", args.categorical_indices),
                        ("--categorical-kinds", args.categorical_kinds),
                    )
                    if val is not None
                ]
                if adaptive_only:
                    raise ValidationError(
                        f"Adaptive-only flags {adaptive_only} are unsupported with --engine pipeline; pass --engine adaptive"
                    )
            cat_indices = _parse_categorical_indices(args.categorical_indices) if args.categorical_indices is not None else None
            cat_kinds = _parse_categorical_kinds(args.categorical_kinds) if args.categorical_kinds is not None else None
            X_rows, y_vals, cols = _load_csv_dataset(args.csv, args.target, args.task)
            if args.engine == "pipeline":
                from amde_v8.pipeline import DiscoveryPipeline

                pipe = DiscoveryPipeline(args.out, agkti_package_dir=args.agkti if args.agkti.is_dir() else None)
                rep = pipe.run(
                    X_rows,
                    y_vals,
                    cols,
                    run_id=args.run_id,
                    dataset_id=args.csv.stem,
                    task=args.task,
                    cv_folds=args.cv_folds,
                    seed=args.seed,
                    budget=args.budget,
                )
                payload = rep.to_dict()
                payload["next_replay_cmd"] = f"amde-v8 replay --ws {args.out} --bundle {rep.report_artifact_sha256}"
                _emit(payload, human=human)
                return 0 if rep.status == "VERIFIED" else 2
            from amde_v8.discovery_engine import AdaptiveDiscoveryEngine

            eng = AdaptiveDiscoveryEngine(args.out)
            rep_a = eng.discover_tabular(
                X_rows,
                y_vals,
                feature_columns=cols,
                task=args.task,
                run_id=args.run_id,
                dataset_id=args.csv.stem,
                time_budget_s=args.time_budget_s,
                seed=args.seed,
                n_jobs=args.n_jobs,
                include_optional_gbdt=args.include_optional_gbdt,
                execution_profile=args.execution_profile,
                pruning_policy=args.pruning_policy,
                enable_feature_evolution=args.enable_feature_evolution,
                enable_stacking=args.enable_stacking,
                categorical_indices=cat_indices,
                categorical_kinds=cat_kinds,
            )
            payload_a = rep_a.to_dict()
            payload_a["next_replay_cmd"] = f"amde-v8 replay --ws {args.out} --bundle {rep_a.report_artifact_sha256}"
            _emit(payload_a, human=human)
            return 0 if rep_a.verification_status == "VERIFIED" else 2

        if args.group == "distributed-status":
            from amde_v8.distributed import list_distributed_backends

            _emit(
                {
                    "backends": list_distributed_backends(),
                    "cluster_qualification": "INTERFACE_READY_UNQUALIFIED_NO_CLUSTER",
                },
                human=human,
            )
            return 0

        if args.group == "unified-status":
            from amde_v8.unified_bridge import build_unified_platform_status

            _emit(
                build_unified_platform_status(agkti_dir=args.agkti, git_dir=args.git_dir),
                human=human,
            )
            return 0

        if args.group == "capabilities":
            from amde_v8.capability_registry import build_default_capability_registry

            reg = build_default_capability_registry()
            matches = reg.query(
                task_family=args.task,
                modality=args.modality,
                allowed_profiles=(args.profile,),
                only_qualified=bool(args.qualified_only),
            )
            _emit({"count": len(matches), "capabilities": matches}, human=human)
            return 0

        if args.group == "task-plan":
            from amde_v8.task_contract import BudgetSpec
            from amde_v8.task_intelligence import inspect_and_plan_task

            plan = inspect_and_plan_task(
                task_id=args.task_id,
                modality=args.modality,
                task_hint=args.hint,
                budget=BudgetSpec(time_budget_s=args.budget_s),
            )
            _emit(plan.to_dict(), human=human)
            return 0

        if args.group == "primitives":
            from amde_v8.primitive_library import compose_primitives, list_primitives

            if args.compose:
                steps = [s.strip() for s in args.compose.split(",") if s.strip()]
                comp = compose_primitives("cli-comp", steps)
                _emit({"composition": comp.steps, "simplified": comp.simplified_steps, "flops": comp.total_flops}, human=human)
            else:
                _emit({"primitives": list_primitives()}, human=human)
            return 0

        if args.group == "compute-plan":
            from amde_v75.resources import HardMemoryEnforcementUnavailableError
            from amde_v8.adaptive_compute import plan_adaptive_compute, probe_os_hard_limit_capability

            try:
                plan = plan_adaptive_compute(
                    max_threads=args.threads,
                    allow_gpu=bool(args.allow_gpu),
                    require_hard_limit=bool(args.require_hard_limit),
                )
                _emit({"plan": plan.to_dict(), "os_probe": probe_os_hard_limit_capability()}, human=human)
                return 0
            except HardMemoryEnforcementUnavailableError as exc:
                _emit({"error": "HardMemoryEnforcementUnavailableError", "message": str(exc)}, human=human)
                return 2

        if args.group == "sdk-validate":
            from amde_v8.sdk import validate_sdk_manifest

            man = validate_sdk_manifest(_load_json_arg(args.spec))
            _emit({"valid": True, "manifest": man.to_dict()}, human=human)
            return 0

        if args.group == "profile":
            from amde_v8.profiles import inspect_profile, list_profiles

            _emit(list_profiles() if args.cmd == "list" else inspect_profile(args.name), human=human)
            return 0

        if args.group == "modality":
            from amde_v8.nd_data import NDTensorContract, list_modalities

            if args.cmd == "list":
                _emit(list_modalities(), human=human)
                return 0
            raw = _load_json_arg(args.spec)
            raw["shape"] = tuple(raw["shape"])
            raw["axis_roles"] = tuple(raw["axis_roles"])
            if raw.get("strides") is not None:
                raw["strides"] = tuple(raw["strides"])
            _emit(NDTensorContract(**raw).validate(), human=human)
            return 0

        if args.group == "task-inspect":
            from amde_v8.nd_data import NDTensorContract

            raw = _load_json_arg(args.spec)
            if "modality" in raw:
                raw["shape"] = tuple(raw["shape"])
                raw["axis_roles"] = tuple(raw["axis_roles"])
                _emit({"kind": "nd_contract", "validation": NDTensorContract(**raw).validate()}, human=human)
            else:
                _emit({"kind": "task_spec", "keys": sorted(raw.keys()), "summary": raw}, human=human)
            return 0

        if args.group == "plan":
            from amde_v8.pipeline import TabularDiscoveryStrategy

            strat = TabularDiscoveryStrategy()
            cands = strat.propose_candidates({"task": args.task, "refuted_ids": []}, budget=args.budget)
            _emit({"dry_run": bool(args.dry_run), "task": args.task, "strategy": strat.name, "candidates": cands, "executed": False}, human=human)
            return 0

        if args.group == "explain":
            notes = {
                "router": "RegimeAwareOptimizerRouter classifies measurable train-only properties into Regime A (L-BFGS-B), B (AsymmetricMADSelector over norm_mom_rms vs fallback), C (conditioning/overflow conservative handling), or D (uncalibrated VOI pilot planning).",
                "profiles": "Classic = CPU-first offline AutoML (no AIM/LLM/GPU); AIM = World Model + Scientific Discovery + read-only AIM ULTRA GA adapter; FULL = Classic + AIM + N-D contracts + optional SciPy L-BFGS-B + Domain Packs.",
                "voi": "VOI keeps information gain, expected improvement, utility, regret, and cost separate. Calibration remains INSUFFICIENT_EVIDENCE_UNCALIBRATED until n>=42..104 independent clusters clear Brier CI95 & ECE gates.",
                "memory": "memory_limit_enforced is truthfully false on standard POSIX/Windows without cgroup v2 hard limit; RLIMIT_AS is virtual address space, not physical RSS.",
                "secs": "V8 provides durable foundations (ledger, provenance, N-D contracts, IR/E-Graph, regime routing, failure frontier) while keeping unbuilt SECS capabilities explicitly separated on the roadmap.",
            }
            _emit({"topic": args.topic, "explanation": notes[args.topic]}, human=human)
            return 0

        if args.group == "route":
            from amde_v8.optimizer_router import RegimeAwareOptimizerRouter, WorkloadProfile

            geom = _load_json_arg(args.geometry) if args.geometry else None
            prof = WorkloadProfile(
                is_full_batch=not args.minibatch,
                is_deterministic=not args.minibatch,
                dim=args.dim,
                n_samples=args.samples,
                remaining_budget_ms=args.budget_ms,
                nonfinite_or_overflow_risk=bool(args.nonfinite_risk),
            )
            _emit(RegimeAwareOptimizerRouter().route(geom, prof).to_dict(), human=human)
            return 0

        if args.group == "failure-frontier":
            from amde_v8.failure_frontier import FailureFrontierStore, seed_default_v8_frontier

            store = FailureFrontierStore(args.store) if args.store else FailureFrontierStore()
            if not store.entries:
                store.entries = seed_default_v8_frontier()
            if args.cmd == "list":
                _emit({"summary": store.summarize(), "entries": [e.to_dict() for e in store.entries]}, human=human)
                return 0
            _emit(store.check_repeat_risk(args.statement, conditions_tag=args.conditions), human=human)
            return 0

        if args.group == "kaggle":
            from amde_v8.kaggle_readiness import competition_compliance_checklist, validate_submission_file

            if args.cmd == "checklist":
                _emit(competition_compliance_checklist(), human=human)
                return 0
            res = validate_submission_file(
                args.file,
                expected_id_col=args.id_col,
                expected_pred_cols=[x.strip() for x in args.pred_cols.split(",") if x.strip()],
                expected_rows=args.expected_rows,
                min_value=args.min_val,
                max_value=args.max_val,
            )
            _emit(res, human=human)
            return 0 if res["valid"] else 2

        if args.group == "replay":
            ws_dir: Path = args.ws
            if not ws_dir.is_dir():
                raise FileNotFoundError(f"Workspace directory not found: {ws_dir}. Run `amde-v8 discover` or `amde-v8 slice1 run` first.")
            if args.bundle:
                from amde_v75.data import ArtifactRegistry
                from amde_v8.discovery_engine import verify_and_replay_bundle
                from amde_v8.replay_contract import TaskReplaySpec, VerificationReceipt

                bundle_res = verify_and_replay_bundle(ws_dir, args.bundle)
                receipt_check: dict[str, Any] = {"present": False}
                if bundle_res.get("verified"):
                    raw_rep = ArtifactRegistry(ws_dir / "cas").get_bytes(args.bundle)
                    rep_doc = json.loads(raw_rep.decode("utf-8"))
                    if isinstance(rep_doc.get("verification_receipt"), dict) and isinstance(rep_doc.get("replay_spec"), dict):
                        spec_obj = TaskReplaySpec.from_dict(rep_doc["replay_spec"])
                        rec_obj = VerificationReceipt.from_dict(rep_doc["verification_receipt"])
                        r_ok, r_msg = rec_obj.verify_integrity(spec_obj)
                        if r_ok and rec_obj.verdict != "VERIFIED":
                            r_ok = False
                            r_msg = f"receipt_verdict_not_verified:{rec_obj.verdict}"
                        receipt_check = {"present": True, "valid": r_ok, "reason": r_msg, "verdict": rec_obj.verdict, "receipt_sha256": rec_obj.receipt_sha256}
                        if not r_ok:
                            bundle_res["verified"] = False
                            bundle_res["reason"] = f"receipt_invalid:{r_msg}"
                bundle_res["receipt_check"] = receipt_check
                _emit(bundle_res, human=human)
                return 0 if bundle_res.get("verified") else 2
            db_path = ws_dir / "ledger.sqlite3"
            if not db_path.is_file() and (ws_dir / "world_model.sqlite3").is_file():
                db_path = ws_dir / "world_model.sqlite3"
            if not db_path.is_file():
                raise FileNotFoundError(f"No ledger.sqlite3 or world_model.sqlite3 found in {ws_dir}. For discovery bundles pass --bundle <report_artifact_sha256>.")
            from amde_v8.world_model import WorldModelEngine

            with WorldModelEngine(db_path) as wm:
                rep = wm.replay_changes()
                ver = wm.validate_consistency()
            _emit({"db_path": str(db_path), "replay": rep, "consistency": ver}, human=human)
            return 0 if (rep.get("ledger_ok") and ver.get("consistent")) else 2

        if args.group == "evidence":
            from amde_v75.knowledge import AgktiKnowledgeClient
            from amde_v8.domain_packs import DomainPackRegistry

            packs = DomainPackRegistry().validate_all()
            if not args.agkti.is_dir():
                _emit({"agkti_valid": False, "agkti_note": f"AGKTI package dir not found at {args.agkti}; pass --agkti <path>", "domain_packs": packs}, human=human)
                return 0 if packs["all_valid"] else 2
            kc = AgktiKnowledgeClient(args.agkti)
            _emit({"agkti_valid": True, "agkti_sha256": kc.manifest.get("package_sha256"), "agkti_counts": kc.manifest.get("counts"), "domain_packs": packs}, human=human)
            return 0 if packs["all_valid"] else 2

        if args.group == "benchmark-audit":
            ev_dir: Path = args.evidence_dir
            found = {}
            for name in (
                "phase_ab_acceptance_matrix.json",
                "phase_ac_acceptance_matrix.json",
                "phase_ad_acceptance_matrix.json",
                "phase_ae_acceptance_matrix.json",
            ):
                p = ev_dir / name
                if p.is_file():
                    d = json.loads(p.read_text(encoding="utf-8"))
                    found[name] = {k: v["verdict"] for k, v in d.get("verdicts", {}).items()}
            aim_benches = {}
            for name in (
                "aim_six_workload_benchmark_v1.json",
                "aim_six_workload_benchmark_v2.json",
                "aim_six_workload_benchmark_v3.json",
                "aim_six_workload_benchmark_v3_reval.json",
            ):
                p = ev_dir / name
                if p.is_file():
                    d = json.loads(p.read_text(encoding="utf-8"))
                    aim_benches[name] = {
                        "schema": d.get("schema") or d.get("schema_version"),
                        "source_commit": d.get("source_commit") or d.get("git_sha") or d.get("commit"),
                        "elapsed_s": d.get("elapsed_s") or d.get("total_elapsed_s"),
                    }
            phase_k = {}
            for name in ("phase_k_ceiling_challenge_v2.json", "phase_k_ceiling_challenge_v3.json"):
                p = ev_dir / name
                if p.is_file():
                    d = json.loads(p.read_text(encoding="utf-8"))
                    phase_k[name] = {"schema": d.get("schema") or d.get("schema_version"), "baseline_sha": d.get("baseline_sha")}
            out_ba: dict[str, Any] = {
                "evidence_dir": str(ev_dir),
                "matrices_found": len(found),
                "verdicts": found,
                "aim_benchmarks": aim_benches,
                "phase_k_reports": phase_k,
            }
            if not found and not aim_benches:
                out_ba["note"] = f"No evidence artifacts found at {ev_dir}; pass --evidence-dir <path> when running outside a repo checkout."
            _emit(out_ba, human=human)
            return 0

        if args.group == "domain":
            from amde_v8.domain_packs import DomainPackRegistry

            reg = DomainPackRegistry(getattr(args, "packs_dir", None))
            if args.cmd == "list":
                _emit(reg.list_packs(), human=human)
                return 0
            if args.cmd == "validate":
                res = reg.validate_all()
                _emit(res, human=human)
                return 0 if res["all_valid"] else 2
            if args.cmd == "describe":
                _emit(reg.get(args.id).describe(), human=human)
                return 0

        if args.group == "world-model":
            from amde_v8.world_model import WorldModelEngine

            with WorldModelEngine(args.ws / "ledger.sqlite3") as wm:
                if args.cmd == "create-entity":
                    ent = wm.create_entity(args.id, args.type, _load_json_arg(args.attrs), provenance=_load_json_arg(args.provenance), validity_state=args.state)
                    _emit(ent.to_dict(), human=human)
                elif args.cmd == "entities":
                    _emit([e.to_dict() for e in wm.query_entities(entity_type=args.type, validity_state=args.state)], human=human)
                elif args.cmd == "add-relation":
                    rel = wm.add_relation(args.src, args.rel, args.dst, evidence_refs=[x.strip() for x in args.evidence.split(",") if x.strip()], provenance=_load_json_arg(args.provenance))
                    _emit(rel.to_dict(), human=human)
                elif args.cmd == "relations":
                    _emit([r.to_dict() for r in wm.query_relations(source_id=args.src, target_id=args.dst)], human=human)
                elif args.cmd == "transition":
                    _emit(wm.apply_transition(args.id, args.to, provenance=_load_json_arg(args.provenance)).to_dict(), human=human)
                elif args.cmd == "observe":
                    _emit(wm.record_observation(args.id, _load_json_arg(args.data), provenance=_load_json_arg(args.provenance)).to_dict(), human=human)
                elif args.cmd == "contradict":
                    _emit(wm.record_contradiction(args.id, args.claim, evidence_refs=[x.strip() for x in args.evidence.split(",") if x.strip()], provenance=_load_json_arg(args.provenance)).to_dict(), human=human)
                elif args.cmd == "snapshot":
                    _emit(wm.snapshot_state(args.label), human=human)
                elif args.cmd == "replay":
                    _emit(wm.replay_changes(), human=human)
                elif args.cmd == "verify":
                    res = wm.validate_consistency()
                    _emit(res, human=human)
                    return 0 if res["consistent"] else 2
                elif args.cmd == "trace":
                    _emit(wm.trace_evidence(args.id), human=human)
                return 0

        if args.group == "voi":
            from amde_v8.voi import ExperimentCandidateVOI, ValueOfInformationEngine, assess_calibration, evaluate_voi_policies

            if args.cmd == "calibrate":
                _emit(assess_calibration(_load_json_arg(args.probs), _load_json_arg(args.outcomes), baseline_brier=args.baseline_brier), human=human)
                return 0
            raw_cands = [ExperimentCandidateVOI(**c) for c in _load_json_arg(args.candidates)]
            eng = ValueOfInformationEngine()
            if args.cmd in ("score", "rank"):
                scores = [eng.score_candidate(c).to_dict() for c in raw_cands]
                if args.cmd == "rank":
                    scores.sort(key=lambda s: (-s["utility_per_ms"], -s["expected_utility"], s["experiment_id"]))
                _emit(scores, human=human)
                return 0
            if args.cmd == "select":
                sel = eng.select_next(raw_cands, remaining_budget_ms=args.budget_ms, min_expected_utility=args.min_utility)
                _emit(sel, human=human)
                return 0
            if args.cmd == "evaluate":
                _emit(evaluate_voi_policies(raw_cands, _load_json_arg(args.realized), budget_ms=args.budget_ms, seed=args.seed), human=human)
                return 0

        if args.group == "evolution":
            from amde_v75.core import strict_json_loads
            from amde_v75.ledger import WalEventLedger
            from amde_v8.evolution import ControlledSelfEvolution, EvolutionProposal

            evo = ControlledSelfEvolution(args.ws)
            if args.cmd == "propose":
                prop, sha = evo.propose(
                    proposal_id=args.id,
                    bottleneck_summary=args.bottleneck,
                    improvement_hypothesis=args.hypothesis,
                    target_paths=[x.strip() for x in args.targets.split(",") if x.strip()],
                    baseline_metric=_load_json_arg(args.baseline),
                    candidate_metric=_load_json_arg(args.candidate),
                    rollback_plan=args.rollback,
                    independent_verification_passed=bool(args.verified),
                    regression_detected=bool(args.regression),
                )
                _emit({"proposal_sha256": sha, "proposal": prop.to_dict()}, human=human)
                return 0
            if args.cmd == "list":
                with WalEventLedger(args.ws / "ledger.sqlite3") as led:
                    assert led._conn is not None
                    rows = led._conn.execute("SELECT event_id, event_type, payload_json, created_at FROM events WHERE event_type LIKE 'EVOLUTION_%' ORDER BY seq").fetchall()
                _emit([{"event_id": r["event_id"], "event_type": r["event_type"], "payload": strict_json_loads(r["payload_json"]), "created_at": r["created_at"]} for r in rows], human=human)
                return 0
            data = strict_json_loads(evo.registry.get_bytes(args.sha).decode("utf-8"))
            prop = EvolutionProposal(**data)
            if args.cmd == "inspect":
                _emit(prop.to_dict(), human=human)
                return 0
            if args.cmd == "verify-gate":
                evo.check_apply_allowed(prop, human_approved=bool(args.human_approved))
                _emit({"allowed": True, "proposal_id": prop.proposal_id, "proposal_sha256": args.sha, "note": "proposal-only CLI does not auto-modify files"}, human=human)
                return 0
            if args.cmd in ("approve", "reject"):
                ev_type = "EVOLUTION_APPROVED_RECORD" if args.cmd == "approve" else "EVOLUTION_REJECTED_RECORD"
                with WalEventLedger(args.ws / "ledger.sqlite3") as led:
                    import hashlib

                    note_h = hashlib.sha256(args.note.encode("utf-8")).hexdigest()[:8]
                    ev = led.append(f"evo:{args.cmd}:{args.sha[:12]}:{note_h}", ev_type, {"proposal_sha256": args.sha, "note": args.note}, actor="human_reviewer")
                _emit({"recorded": ev_type, "proposal_sha256": args.sha, "event_sha256": ev["event_sha256"], "note": "recorded only; no source files modified"}, human=human)
                return 0

        if args.group == "slice1" and args.cmd == "run":
            from amde_v75.classic import build_synthetic_classification_fixture
            from amde_v8.pipeline import DiscoveryPipeline

            X, y, cols = build_synthetic_classification_fixture(n_samples=120, seed=42)
            pipe = DiscoveryPipeline(args.out, agkti_package_dir=args.agkti if args.agkti.is_dir() else None)
            rep = pipe.run(X, y, cols, run_id=args.run_id, budget=args.budget)
            _emit(rep.to_dict(), human=human)
            return 0 if rep.status == "VERIFIED" else 2

        if args.group == "slice2" and args.cmd == "run":
            from amde_v8.algo_discovery import AlgorithmDiscoveryEngine

            eng = AlgorithmDiscoveryEngine(args.out, agkti_package_dir=args.agkti if args.agkti.is_dir() else None)
            rep = eng.discover(run_id=args.run_id, max_candidates=args.budget)
            _emit(rep.to_dict(), human=human)
            return 0 if rep.status == "VERIFIED" else 2

        if args.group == "slice3":
            from amde_v8.knowledge_atlas import KnowledgeAtlas
            from amde_v8.scientific import ScientificDiscoveryEngine

            if args.cmd == "run":
                eng = ScientificDiscoveryEngine(args.out, agkti_package_dir=args.agkti if args.agkti.is_dir() else None)
                _emit(eng.run_pipeline(run_id=args.run_id, n_seeds=args.seeds, seed_start=args.seed_start), human=human)
                return 0
            if args.cmd == "hypotheses":
                with KnowledgeAtlas(args.ws / "knowledge_atlas.sqlite3") as atlas:
                    _emit(atlas.list_nodes(node_kind="hypothesis"), human=human)
                return 0
            if args.cmd == "discoveries":
                with KnowledgeAtlas(args.ws / "knowledge_atlas.sqlite3") as atlas:
                    _emit(atlas.list_nodes(node_kind="evidence"), human=human)
                return 0
            if args.cmd == "report":
                data = json.loads((args.ws / "scientific_report.json").read_text(encoding="utf-8"))
                args.out.write_text(ScientificDiscoveryEngine.render_markdown_report(data), encoding="utf-8")
                _emit({"wrote": str(args.out)}, human=human)
                return 0

        if args.group == "anmc":
            from amde_v8.anmc import ANMC_DISABLE_ENV, ANMC_VERSION, is_anmc_disabled
            from amde_v8.anmc.runtime import check_onnxruntime_safe_version
            from amde_v8.native_kernels import backend_used

            if args.cmd == "status":
                ok_ort, ort_info = check_onnxruntime_safe_version()
                _emit(
                    {
                        "anmc_version": ANMC_VERSION,
                        "kill_switch_env": ANMC_DISABLE_ENV,
                        "disabled": is_anmc_disabled(),
                        "allow_auto_download": False,
                        "native_kernels_backend": backend_used(),
                        "onnxruntime_safe": ok_ort,
                        "onnxruntime_info": ort_info,
                        "heavy_ml_loaded": any(m in sys.modules for m in ("numpy", "sklearn", "torch", "lightgbm")),
                    },
                    human=human,
                )
                return 0
            if args.cmd == "doctor":
                ok_ort, ort_info = check_onnxruntime_safe_version()
                wdir: Path = args.weights_dir
                cached = sorted(p.name for p in wdir.iterdir() if p.is_dir()) if wdir.is_dir() else []
                _emit(
                    {
                        "anmc_version": ANMC_VERSION,
                        "disabled": is_anmc_disabled(),
                        "allow_auto_download": False,
                        "native_kernels_backend": backend_used(),
                        "onnxruntime_safe": ok_ort,
                        "onnxruntime_info": ort_info,
                        "weights_dir": str(wdir),
                        "weights_dir_exists": wdir.is_dir(),
                        "cached_model_dirs": cached,
                        "policy_excluded_models": ["microsoft/wavlm-base-plus:CC-BY-SA-3.0"],
                        "heavy_ml_loaded": any(m in sys.modules for m in ("numpy", "sklearn", "torch", "lightgbm")),
                    },
                    human=human,
                )
                return 0

        if args.group == "telemetry":
            if args.cmd == "summary":
                lpath: Path = args.ledger
                if not lpath.is_file():
                    raise FileNotFoundError(f"Ledger not found: {lpath}")
                rows = [json.loads(line) for line in lpath.read_text(encoding="utf-8").splitlines() if line.strip()]
                verdicts: dict[str, int] = {}
                for r in rows:
                    v = str(r.get("gate_verdict", "UNKNOWN"))
                    verdicts[v] = verdicts.get(v, 0) + 1
                _emit(
                    {
                        "ledger": str(lpath),
                        "entries": len(rows),
                        "wp_ids": [r.get("wp_id") for r in rows],
                        "verdict_counts": verdicts,
                        "network_upload": False,
                    },
                    human=human,
                )
                return 0

        return 1
    except (ValidationError, SecurityBoundaryError, FileNotFoundError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        _emit(
            {
                "error": type(exc).__name__,
                "message": str(exc),
                "hint": "Run `amde-v8 <subcommand> --help` for expected arguments and JSON schema.",
            },
            human=human,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
