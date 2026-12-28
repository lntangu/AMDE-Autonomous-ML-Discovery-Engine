"""AMDE 4.0 Multi-Objective Pareto Archive & Hypervolume Evaluation.

Maintains non-dominated frontier across:
1. Loss = -Accuracy (Minimize)
2. Inference Latency ms (Minimize)
3. Memory Consumption MB (Minimize)

Guarantees:
- Default `capacity=None`: Exact, unconstrained Pareto frontier preservation.
  Every mathematically non-dominated candidate discovered is retained.
- Optional Bounded Capacity: When `capacity` is set, uses NSGA-II Crowding Distance
  pruning with strict extreme-point retention (min loss, min latency, min memory).
  This preserves multi-objective trade-offs and frontier spread rather than collapsing
  to single-objective loss optimization.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from amde.core.contracts import Candidate


class ParetoArchive:
    """Non-dominated Pareto archive for multi-objective discovery."""

    def __init__(self, capacity: Optional[int] = None):
        """Initializes the archive.

        Args:
            capacity: Maximum number of frontier points to retain.
                      Defaults to None, guaranteeing exact unconstrained
                      Pareto preservation without approximation.
                      When set to an integer, bounded capacity is enforced
                      via crowding-distance diversity preservation.
        """
        self.capacity = capacity
        # Each entry: {"candidate": Candidate, "candidate_hash": str, "objectives": tuple, "loss": float, "latency": float, "memory": float}
        self.frontier: list[dict[str, Any]] = []

    def dominates(self, obj_a: Sequence[float], obj_b: Sequence[float]) -> bool:
        """Determines whether objective vector a Pareto-dominates vector b (all objectives minimized)."""
        at_least_as_good = all(a <= b for a, b in zip(obj_a, obj_b))
        strictly_better = any(a < b for a, b in zip(obj_a, obj_b))
        return at_least_as_good and strictly_better

    def _prune_crowding_distance(
        self, points: list[dict[str, Any]], target_capacity: int
    ) -> list[dict[str, Any]]:
        """Multi-objective diversity retention policy (NSGA-II Crowding Distance).

        Preserves:
        1. Extreme frontier solutions for every objective:
           - Best loss (highest accuracy)
           - Best latency (fastest inference)
           - Best memory (lowest memory footprint)
        2. Maximum objective-space coverage by prioritizing points with highest crowding distance.
        """
        n = len(points)
        if n <= target_capacity:
            return points

        crowding = {i: 0.0 for i in range(n)}
        objectives = ("loss", "latency", "memory")

        for obj in objectives:
            sorted_indices = sorted(range(n), key=lambda i: points[i][obj])
            min_val = points[sorted_indices[0]][obj]
            max_val = points[sorted_indices[-1]][obj]
            val_range = max_val - min_val

            # Extreme points receive infinite distance to guarantee retention
            crowding[sorted_indices[0]] = float("inf")
            crowding[sorted_indices[-1]] = float("inf")

            if val_range > 1e-9:
                for j in range(1, n - 1):
                    prev_i = sorted_indices[j - 1]
                    next_i = sorted_indices[j + 1]
                    curr_i = sorted_indices[j]
                    crowding[curr_i] += (points[next_i][obj] - points[prev_i][obj]) / val_range

        # Select top target_capacity points by crowding distance (descending),
        # breaking ties deterministically by loss and canonical candidate hash.
        selected = sorted(
            range(n),
            key=lambda i: (
                -crowding[i],
                points[i]["loss"],
                str(points[i].get("candidate_hash", "")),
            ),
        )[:target_capacity]

        return [points[i] for i in sorted(selected)]

    def update(
        self, candidate: Candidate, loss: float, latency: float, memory: float
    ) -> bool:
        """Updates the frontier with a new candidate. Returns True if accepted into the non-dominated set."""
        import math
        try:
            floss, flat, fmem = float(loss), float(latency), float(memory)
        except (ValueError, TypeError):
            return False

        if not (math.isfinite(floss) and math.isfinite(flat) and math.isfinite(fmem)):
            return False

        if flat <= 0.0 or fmem < 0.0:
            return False

        new_obj = (floss, flat, fmem)

        # 0. Check duplicate candidate identity
        for item in self.frontier:
            if item.get("candidate_hash") == candidate.canonical_hash:
                # If already present, don't duplicate; only keep better objectives
                if self.dominates(item["objectives"], new_obj):
                    return False
                break

        # 1. Check if the candidate is dominated by any existing member
        for item in self.frontier:
            if self.dominates(item["objectives"], new_obj):
                return False  # Dominated by existing point

        # 2. Candidate is non-dominated; prune existing members that the new candidate dominates
        pruned_frontier = [
            item for item in self.frontier
            if item.get("candidate_hash") != candidate.canonical_hash
            and not self.dominates(new_obj, item["objectives"])
        ]

        # 3. Add novel point
        pruned_frontier.append({
            "candidate": candidate,
            "candidate_hash": candidate.canonical_hash,
            "objectives": new_obj,
            "loss": float(loss),
            "latency": float(latency),
            "memory": float(memory),
        })

        # 4. Enforce capacity if bounded
        if self.capacity is not None and len(pruned_frontier) > self.capacity:
            pruned_frontier = self._prune_crowding_distance(pruned_frontier, self.capacity)

        self.frontier = pruned_frontier
        return True

    def calculate_2d_hypervolume(self, ref_loss: float = 0.0, ref_latency: float = 50.0) -> float:
        """Calculates 2D hypervolume for loss and latency relative to explicit reference point.

        loss is in [-1.0, 0.0] (where -1.0 is 100% accuracy, 0.0 is 0% accuracy).
        ref_loss = 0.0, ref_latency = 50.0 ms.
        """
        if not self.frontier:
            return 0.0

        # Filter points within reference bounds
        valid_points = [
            (item["loss"], item["latency"])
            for item in self.frontier
            if item["loss"] <= ref_loss and item["latency"] <= ref_latency
        ]
        if not valid_points:
            return 0.0

        # Sort by loss ascending
        sorted_points = sorted(valid_points, key=lambda p: p[0])

        hv = 0.0
        current_latency = ref_latency
        for l, lat in sorted_points:
            if lat < current_latency:
                width = ref_loss - l
                height = current_latency - lat
                hv += width * height
                current_latency = lat

        return round(hv, 4)

    def calculate_3d_hypervolume(
        self,
        ref_loss: float = 0.0,
        ref_latency: float = 50.0,
        ref_memory: float = 100.0,
    ) -> float:
        """Calculates exact 3D hypervolume for (loss, latency, memory) relative to reference point.

        All three objectives are minimized. Uses exact slice decomposition along the memory axis.
        """
        if not self.frontier:
            return 0.0

        valid_points = [
            (item["loss"], item["latency"], item["memory"])
            for item in self.frontier
            if item["loss"] <= ref_loss and item["latency"] <= ref_latency and item["memory"] <= ref_memory
        ]
        if not valid_points:
            return 0.0

        # Extract unique sorted memory bounds up to ref_memory
        memory_coords = sorted(list({p[2] for p in valid_points}))
        if memory_coords[-1] < ref_memory:
            memory_coords.append(ref_memory)

        total_hv = 0.0
        for i in range(len(memory_coords) - 1):
            m_low = memory_coords[i]
            m_high = memory_coords[i + 1]
            thickness = m_high - m_low
            if thickness <= 0.0:
                continue

            # Points dominating slice [m_low, m_high] in memory must have p.memory <= m_low
            active_2d = [
                (p[0], p[1])
                for p in valid_points
                if p[2] <= m_low
            ]
            if not active_2d:
                continue

            # Compute 2D hypervolume of active points on (loss, latency) plane
            sorted_2d = sorted(active_2d, key=lambda p: p[0])
            slice_hv = 0.0
            current_lat = ref_latency
            for l, lat in sorted_2d:
                if lat < current_lat:
                    slice_hv += (ref_loss - l) * (current_lat - lat)
                    current_lat = lat

            total_hv += slice_hv * thickness

        return round(total_hv, 4)

    def get_out_of_bounds_count(
        self,
        ref_loss: float = 0.0,
        ref_latency: float = 50.0,
        ref_memory: Optional[float] = None,
    ) -> int:
        """Counts the number of candidate points in the frontier exceeding the reference point."""
        count = 0
        for item in self.frontier:
            oob = (item["loss"] > ref_loss) or (item["latency"] > ref_latency)
            if ref_memory is not None and item.get("memory", 0.0) > ref_memory:
                oob = True
            if oob:
                count += 1
        return count

    def __len__(self) -> int:
        return len(self.frontier)
