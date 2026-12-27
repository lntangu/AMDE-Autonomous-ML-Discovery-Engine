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
        """Verify DAG acyclicity and Pearl's backdoor criterion (mutilated-graph d-separation)."""
        nodes = {u for u, _ in self.dag_edges} | {v for _, v in self.dag_edges}
        if self.treatment not in nodes or self.outcome not in nodes:
            raise ValidationError("Treatment and outcome must appear in dag_edges")
        if self.treatment == self.outcome:
            raise ValidationError("Treatment and outcome must be distinct nodes")
        if self.unobserved_confounders_possible:
            return {
                "identifiable": False,
                "status": "UNIDENTIFIED_OBSERVATIONAL_ONLY",
                "reason": "unobserved_confounders_not_ruled_out",
                "assumptions": list(self.assumptions),
            }
        adj_set = set(self.adjustment_set)
        if self.treatment in adj_set or self.outcome in adj_set:
            raise ValidationError("Treatment and outcome cannot belong to adjustment_set")

        children: dict[str, set[str]] = {nd: set() for nd in nodes}
        parents: dict[str, set[str]] = {nd: set() for nd in nodes}
        for u, v in self.dag_edges:
            if u == v:
                raise ValidationError(f"Self-loop rejected in DAG: {u}->{v}")
            children[u].add(v)
            parents[v].add(u)

        # Acyclicity check via Kahn's topological sort
        indeg = {nd: len(parents[nd]) for nd in nodes}
        q = [nd for nd in nodes if indeg[nd] == 0]
        visited_cnt = 0
        while q:
            cur = q.pop()
            visited_cnt += 1
            for nxt in children[cur]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    q.append(nxt)
        if visited_cnt != len(nodes):
            raise ValidationError("Cyclic graph rejected: backdoor criterion requires a DAG")

        def _ancestors(targets: set[str], pa_map: dict[str, set[str]]) -> set[str]:
            seen: set[str] = set()
            stack = list(targets)
            while stack:
                cur = stack.pop()
                if cur not in seen:
                    seen.add(cur)
                    stack.extend(pa_map.get(cur, ()))
            return seen

        # Descendants of treatment cannot be conditioned on (mediators / post-treatment bias)
        desc_t: set[str] = set()
        stack_d = list(children[self.treatment])
        while stack_d:
            cur = stack_d.pop()
            if cur not in desc_t:
                desc_t.add(cur)
                stack_d.extend(children[cur])
        bad_desc = sorted(adj_set & desc_t)
        if bad_desc:
            return {
                "identifiable": False,
                "status": "UNIDENTIFIED_POST_TREATMENT_ADJUSTMENT",
                "descendants_in_adjustment": bad_desc,
                "assumptions": list(self.assumptions),
            }

        # Common ancestors check first for informative missing_confounders reporting
        anc_t = _ancestors(parents[self.treatment], parents)
        anc_y = _ancestors(parents[self.outcome], parents)
        confounders = (anc_t & anc_y) - {self.treatment, self.outcome}
        missing = sorted(confounders - adj_set)
        if missing:
            return {
                "identifiable": False,
                "status": "UNIDENTIFIED_MISSING_BACKDOOR_ADJUSTMENT",
                "missing_confounders": missing,
                "assumptions": list(self.assumptions),
            }

        # Real Bayes-ball d-separation on mutilated graph G_{\underline{T}} (drop outgoing edges from T)
        ch_mut = {nd: (set() if nd == self.treatment else set(children[nd])) for nd in nodes}
        pa_mut = {nd: {p for p in parents[nd] if p != self.treatment} for nd in nodes}
        anc_z = _ancestors(adj_set, pa_mut) | adj_set
        # Traverse (node, direction: 'up' arrived from child, 'down' arrived from parent)
        queue_bb: list[tuple[str, str]] = [(self.treatment, "up")]
        seen_bb: set[tuple[str, str]] = set()
        open_backdoor = False
        while queue_bb:
            node, direction = queue_bb.pop()
            if (node, direction) in seen_bb:
                continue
            seen_bb.add((node, direction))
            if node == self.outcome:
                open_backdoor = True
                break
            if direction == "up" and node not in adj_set:
                for p in pa_mut[node]:
                    queue_bb.append((p, "up"))
                for c in ch_mut[node]:
                    queue_bb.append((c, "down"))
            elif direction == "down":
                if node not in adj_set:
                    for c in ch_mut[node]:
                        queue_bb.append((c, "down"))
                if node in anc_z:
                    for p in pa_mut[node]:
                        queue_bb.append((p, "up"))
        if open_backdoor:
            return {
                "identifiable": False,
                "status": "UNIDENTIFIED_OPEN_BACKDOOR_PATH",
                "reason": "collider_or_backdoor_path_open_given_adjustment_set",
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
    feat_cols = [contract.treatment, *contract.adjustment_set]
    d = len(feat_cols) + 1  # dedicated final intercept slot (never collides with column named "1")
    if len(rows) < max(8, d):
        raise ValidationError(f"Need >= {max(8, d)} rows for backdoor regression estimate")
    xtx = [[0.0] * d for _ in range(d)]
    xty = [0.0] * d
    for r_idx, r in enumerate(rows):
        x: list[float] = []
        for c in feat_cols:
            raw_v = r[c]
            if isinstance(raw_v, bool) or not math.isfinite(float(raw_v)):
                raise ValidationError(f"Non-finite/bool covariate {c!r} at row {r_idx}")
            x.append(float(raw_v))
        x.append(1.0)
        raw_y = r[contract.outcome]
        if isinstance(raw_y, bool) or not math.isfinite(float(raw_y)):
            raise ValidationError(f"Non-finite/bool outcome {contract.outcome!r} at row {r_idx}")
        y = float(raw_y)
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
            raise ValidationError("Singular design matrix in backdoor ATE regression")
        div = mat[col][col]
        for j in range(col, d + 1):
            mat[col][j] /= div
        for rr in range(d):
            if rr != col:
                fac = mat[rr][col]
                for j in range(col, d + 1):
                    mat[rr][j] -= fac * mat[col][j]
    beta_treat = mat[0][d]
    if not math.isfinite(beta_treat):
        raise ValidationError("Non-finite ATE estimate")
    return {
        **ident,
        "ate_estimate": round(beta_treat, 6),
        "causal_claim_allowed": True,
        "sensitivity_note": "Valid only if linear SCM and DAG edges are correctly specified.",
        "n_rows": len(rows),
    }


def correlation_warning(xs: Sequence[float], ys: Sequence[float]) -> dict[str, Any]:
    """Return Pearson r explicitly tagged as NON-CAUSAL association."""
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValidationError("correlation_warning requires equal-length sequences with >= 2 elements")
    fx = [float(x) for x in xs]
    fy = [float(y) for y in ys]
    if any(isinstance(x, bool) for x in xs) or any(isinstance(y, bool) for y in ys) or any(not math.isfinite(x) for x in fx) or any(not math.isfinite(y) for y in fy):
        raise ValidationError("correlation_warning requires finite non-bool numeric values")
    n = len(fx)
    mx = sum(fx) / n
    my = sum(fy) / n
    dx = [x - mx for x in fx]
    dy = [y - my for y in fy]
    sx = max(abs(v) for v in dx)
    sy = max(abs(v) for v in dy)
    if sx == 0.0 or sy == 0.0:
        return {"pearson_r": 0.0, "causal": False, "note": "Observational correlation is NOT causal."}
    sdx = [v / sx for v in dx]
    sdy = [v / sy for v in dy]
    num = sum(a * b for a, b in zip(sdx, sdy, strict=True))
    den = math.sqrt(sum(a * a for a in sdx) * sum(b * b for b in sdy))
    return {"pearson_r": round(num / max(den, 1e-15), 6), "causal": False, "note": "Observational correlation is NOT causal."}


__all__ = [
    "CausalQueryContract",
    "FailureDiagnosisEngine",
    "FailureSignature",
    "correlation_warning",
    "estimate_linear_ate_with_backdoor",
]
