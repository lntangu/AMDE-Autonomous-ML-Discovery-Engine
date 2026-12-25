"""Phase AL: Failure Diagnosis Engine & Explicit Causal Reasoning Contracts.

Integrates directly with `FailureFrontierStore` and read-only `AgktiKnowledgeClient`.
Causal module strictly refuses observational causal claims when confounding or
identification assumptions are missing (`UNIDENTIFIED_OBSERVATIONAL_ONLY`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

from amde_v75.core import ValidationError
from amde_v75.knowledge import AgktiKnowledgeClient
from amde_v8.failure_frontier import FailureFrontierStore, jaccard_similarity, seed_default_v8_frontier


@dataclass(frozen=True)
class FailureSignature:
    error_class: str
    message: str
    component: str
    conditions_tag: str = "default"
    dependencies: tuple[str, ...] = ()


class FailureDiagnosisEngine:
    """Structured failure diagnosis with recurrence, AGKTI rule linkage, and recovery guidance."""

    def __init__(
        self,
        *,
        frontier: FailureFrontierStore | None = None,
        agkti_client: AgktiKnowledgeClient | None = None,
    ) -> None:
        self.frontier = frontier or FailureFrontierStore()
        if not self.frontier.entries:
            self.frontier.entries = seed_default_v8_frontier()
        self.agkti_client = agkti_client
        self._seen_counts: dict[str, int] = {}

    def diagnose(self, sig: FailureSignature) -> dict[str, Any]:
        key = f"{sig.component}:{sig.error_class}:{sig.conditions_tag}"
        self._seen_counts[key] = self._seen_counts.get(key, 0) + 1
        query_text = f"{sig.error_class} {sig.message} {sig.component}"
        repeat_risk = self.frontier.check_repeat_risk(query_text, conditions_tag=sig.conditions_tag)

        candidates: list[dict[str, Any]] = []
        for entry in self.frontier.entries:
            sim = jaccard_similarity(query_text, f"{entry.statement} {entry.root_cause} {entry.domain}")
            if sim > 0.0:
                candidates.append({
                    "entry_id": entry.entry_id,
                    "similarity": round(sim, 4),
                    "state": entry.state,
                    "root_cause": entry.root_cause,
                    "next_experiment": entry.next_experiment,
                })
        candidates.sort(key=lambda c: (-c["similarity"], c["entry_id"]))

        agkti_matches: list[dict[str, Any]] = []
        if self.agkti_client is not None:
            tokens = [sig.error_class, sig.component.split(".")[-1]]
            tokens.extend(t.strip(".,:;()[]{}") for t in sig.message.split() if len(t) >= 4)
            seen_tok: set[str] = set()
            for tok in tokens:
                lt = tok.lower()
                if not lt or lt in seen_tok:
                    continue
                seen_tok.add(lt)
                for fm in self.agkti_client.query_failure_modes(lt)[:3]:
                    if fm not in agkti_matches:
                        agkti_matches.append(fm)
                if len(agkti_matches) >= 5:
                    break

        return {
            "signature_key": key,
            "recurrence_count": self._seen_counts[key],
            "dependencies": list(sig.dependencies),
            "repeat_risk": repeat_risk,
            "ranked_root_causes": candidates[:5],
            "agkti_failure_modes": agkti_matches[:5],
            "recovery_recommendation": (
                candidates[0]["next_experiment"] if candidates else "Capture minimal reproduction and inspect component invariants."
            ),
        }


# ---------------------------------------------------------------------------
# Explicit Causal Contract & Linear Structural Causal Model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CausalQueryContract:
    treatment: str
    outcome: str
    adjustment_set: tuple[str, ...]
    dag_edges: tuple[tuple[str, str], ...]
    assumptions: tuple[str, ...]
    unobserved_confounders_possible: bool = True

    def check_identifiability(self) -> dict[str, Any]:
        """Refuse causal claims when backdoor assumptions or confounding checks fail."""
        nodes = {u for u, _ in self.dag_edges} | {v for _, v in self.dag_edges}
        if self.treatment not in nodes or self.outcome not in nodes:
            raise ValidationError("Treatment and outcome must appear in dag_edges")
        if self.unobserved_confounders_possible:
            return {
                "identifiable": False,
                "status": "UNIDENTIFIED_OBSERVATIONAL_ONLY",
                "reason": "unobserved_confounders_not_ruled_out",
                "assumptions": list(self.assumptions),
            }
        # Find common ancestors (backdoor confounders): Z -> treatment and Z -> outcome
        parents: dict[str, set[str]] = {}
        for u, v in self.dag_edges:
            parents.setdefault(v, set()).add(u)

        def _ancestors(node: str) -> set[str]:
            seen: set[str] = set()
            stack = list(parents.get(node, ()))
            while stack:
                cur = stack.pop()
                if cur not in seen:
                    seen.add(cur)
                    stack.extend(parents.get(cur, ()))
            return seen

        confounders = (_ancestors(self.treatment) & _ancestors(self.outcome)) - {self.treatment, self.outcome}
        missing = sorted(confounders - set(self.adjustment_set))
        if missing:
            return {
                "identifiable": False,
                "status": "UNIDENTIFIED_MISSING_BACKDOOR_ADJUSTMENT",
                "missing_confounders": missing,
                "assumptions": list(self.assumptions),
            }
        return {
            "identifiable": True,
            "status": "IDENTIFIED_BACKDOOR_CONDITIONAL_ON_DAG",
            "confounders_adjusted": sorted(confounders),
            "assumptions": list(self.assumptions),
        }


def estimate_linear_ate_with_backdoor(
    contract: CausalQueryContract,
    rows: Sequence[Mapping[str, float]],
) -> dict[str, Any]:
    """Estimate linear ATE under explicit backdoor identification; refuse otherwise."""
    ident = contract.check_identifiability()
    if not ident["identifiable"]:
        return {**ident, "ate_estimate": None, "causal_claim_allowed": False}
    if len(rows) < 8:
        raise ValidationError("Need >= 8 rows for backdoor regression estimate")
    cols = [contract.treatment, *contract.adjustment_set, "1"]
    d = len(cols)
    xtx = [[0.0] * d for _ in range(d)]
    xty = [0.0] * d
    for r in rows:
        x = [float(r[c]) if c != "1" else 1.0 for c in cols]
        y = float(r[contract.outcome])
        for i in range(d):
            xty[i] += x[i] * y
            for j in range(d):
                xtx[i][j] += x[i] * x[j]
    for i in range(d - 1):
        xtx[i][i] += 1e-8
    mat = [xtx[i][:] + [xty[i]] for i in range(d)]
    for col in range(d):
        piv = max(range(col, d), key=lambda rr: abs(mat[rr][col]))
        mat[col], mat[piv] = mat[piv], mat[col]
        if abs(mat[col][col]) < 1e-12:
            continue
        div = mat[col][col]
        for j in range(col, d + 1):
            mat[col][j] /= div
        for rr in range(d):
            if rr != col:
                fac = mat[rr][col]
                for j in range(col, d + 1):
                    mat[rr][j] -= fac * mat[col][j]
    beta_treat = mat[0][d]
    return {
        **ident,
        "ate_estimate": round(beta_treat, 6),
        "causal_claim_allowed": True,
        "sensitivity_note": "Valid only if linear SCM and DAG edges are correctly specified.",
        "n_rows": len(rows),
    }


def correlation_warning(xs: Sequence[float], ys: Sequence[float]) -> dict[str, Any]:
    """Return Pearson r explicitly tagged as NON-CAUSAL association."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) + 1e-12
    return {"pearson_r": round(num / den, 6), "causal": False, "note": "Observational correlation is NOT causal."}


__all__ = [
    "CausalQueryContract",
    "FailureDiagnosisEngine",
    "FailureSignature",
    "correlation_warning",
    "estimate_linear_ate_with_backdoor",
]
