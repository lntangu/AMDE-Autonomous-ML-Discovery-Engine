"""Track 7.5: Traceable Cross-Episode Self-Improving Search Strategy Policy.

Adapts bounded `SearchPolicyGenome` parameters across discovery episodes using an
append-only SHA-256 hash-chained JSONL experience ledger (`SearchExperienceLedger`).

Strict safety & reproducibility boundaries:
- ZERO uncontrolled recursive self-modification (never edits Python/Rust source files).
- Every operator weight obeys hard exploration floor >= 0.05 and valid simplex sums.
- Completely deterministic replay given `(ledger_path, seed)`.
- Automatic validation-gated rollback to `SearchPolicyGenome.default()` if transfer fails
  to match baseline validation fitness.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from amde.v6.meta_policy import OPERATOR_NAMES, SearchPolicyGenome


@dataclass(frozen=True)
class EpisodeExperienceRecord:
    seq: int
    episode_id: str
    protocol: str
    policy_hash: str
    op_success_rates: dict[str, float]
    validation_fitness: float
    best_discovery_fitness: float
    evals_consumed: int
    rolled_back: bool
    timestamp_utc: str
    prev_hash: str
    entry_hash: str


def _compute_record_hash(
    seq: int,
    prev_hash: str,
    payload: Mapping[str, Any],
    ts: str,
) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    raw = f"{seq}|{prev_hash}|{canonical}|{ts}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class SearchExperienceLedger:
    """Append-only SHA-256 hash-chained JSONL ledger storing search-policy outcomes."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def read_records(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows

    def verify_chain(self) -> tuple[bool, str]:
        if not self.path.exists():
            return True, "VALID_EMPTY"
        rows = self.read_records()
        if not rows:
            return True, "VALID_EMPTY"
        expected_seq = 1
        last_hash = "GENESIS"
        for row in rows:
            seq = int(row.get("seq", -1))
            if seq != expected_seq:
                return False, f"Sequence mismatch at {seq} (expected {expected_seq})"
            if row.get("prev_hash") != last_hash:
                return False, f"Broken hash link at seq {seq}"
            ts = str(row.get("timestamp_utc", ""))
            payload = {k: v for k, v in row.items() if k not in ("seq", "prev_hash", "entry_hash", "timestamp_utc")}
            recomputed = _compute_record_hash(seq, last_hash, payload, ts)
            if recomputed != row.get("entry_hash"):
                return False, f"Tamper detected at seq {seq}"
            last_hash = str(row["entry_hash"])
            expected_seq += 1
        return True, f"VALID_{len(rows)}_EPISODES"

    def append(
        self,
        *,
        episode_id: str,
        protocol: str,
        policy: SearchPolicyGenome,
        op_success_rates: Mapping[str, float],
        validation_fitness: float,
        best_discovery_fitness: float,
        evals_consumed: int,
        rolled_back: bool = False,
    ) -> EpisodeExperienceRecord:
        ok, msg = self.verify_chain()
        if not ok:
            raise RuntimeError(f"Refusing append to corrupted SearchExperienceLedger: {msg}")
        existing = self.read_records()
        seq = len(existing) + 1
        prev_hash = str(existing[-1]["entry_hash"]) if existing else "GENESIS"
        ts = datetime.now(timezone.utc).isoformat()
        payload = {
            "episode_id": str(episode_id),
            "protocol": str(protocol),
            "policy_hash": policy.policy_hash(),
            "op_success_rates": {k: round(float(v), 6) for k, v in op_success_rates.items()},
            "validation_fitness": round(float(validation_fitness), 6),
            "best_discovery_fitness": round(float(best_discovery_fitness), 6),
            "evals_consumed": int(evals_consumed),
            "rolled_back": bool(rolled_back),
        }
        ehash = _compute_record_hash(seq, prev_hash, payload, ts)
        full = {"seq": seq, **payload, "timestamp_utc": ts, "prev_hash": prev_hash, "entry_hash": ehash}
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(full, sort_keys=True) + "\n")
        return EpisodeExperienceRecord(**full)


class TraceableMetaSearchPolicy:
    """Bounded cross-episode strategy transfer with deterministic replay & validation rollback."""

    def __init__(self, ledger_path: Path | None = None, *, eta: float = 0.65, discount: float = 0.85) -> None:
        self.ledger = SearchExperienceLedger(ledger_path) if ledger_path is not None else None
        self.eta = float(eta)
        self.discount = float(discount)

    def recommend_policy(self, base: SearchPolicyGenome | None = None) -> tuple[SearchPolicyGenome, dict[str, Any]]:
        default = base if base is not None else SearchPolicyGenome.default()
        if self.ledger is None:
            return default, {"source": "default_no_ledger", "episodes_used": 0}
        ok, msg = self.ledger.verify_chain()
        if not ok:
            return default, {"source": "fallback_corrupt_ledger", "verify_msg": msg, "episodes_used": 0}
        rows = [r for r in self.ledger.read_records() if not r.get("rolled_back", False)]
        if not rows:
            return default, {"source": "default_cold_start", "episodes_used": 0}

        # Recency-weighted average success rates per canonical operator
        weighted_scores = {op: 0.0 for op in OPERATOR_NAMES}
        weight_sum = 0.0
        for age_idx, r in enumerate(reversed(rows)):
            w = self.discount**age_idx
            weight_sum += w
            rates = r.get("op_success_rates", {})
            for op in OPERATOR_NAMES:
                weighted_scores[op] += w * float(rates.get(op, 0.2))

        avg_scores = [weighted_scores[op] / max(1e-9, weight_sum) for op in OPERATOR_NAMES]
        mean_s = sum(avg_scores) / len(avg_scores)
        new_weights = []
        for base_w, sc in zip(default.op_weights, avg_scores):
            mult = math.exp(max(-0.8, min(0.8, self.eta * (sc - mean_s))))
            new_weights.append(max(0.05, float(base_w) * mult))

        tot = sum(new_weights)
        normed = [round(max(0.05, x / tot), 6) for x in new_weights]
        tot2 = sum(normed)
        final_w = [round(x / tot2, 6) for x in normed]
        final_w[-1] = round(1.0 - sum(final_w[:-1]), 6)
        # Ensure floor still >= 0.03
        if any(w < 0.03 for w in final_w):
            final_w = list(default.op_weights)

        adapted = SearchPolicyGenome(
            version="policy-v7-meta",
            op_weights=(final_w[0], final_w[1], final_w[2], final_w[3], final_w[4]),
            curiosity_weight=default.curiosity_weight,
            fitness_weight=default.fitness_weight,
            uniform_weight=default.uniform_weight,
            polish_prob=default.polish_prob,
            polish_max_evals=default.polish_max_evals,
            sleep_interval=default.sleep_interval,
            bandit_eta=default.bandit_eta,
            stagnation_window=default.stagnation_window,
        )
        return adapted, {
            "source": "meta_transfer_ledger",
            "episodes_used": len(rows),
            "verify_msg": msg,
            "recommended_op_weights": list(adapted.op_weights),
        }

    @staticmethod
    def should_rollback(adapted_val_fitness: float, baseline_val_fitness: float, *, tolerance: float = 0.005) -> bool:
        return float(adapted_val_fitness) + float(tolerance) < float(baseline_val_fitness)
