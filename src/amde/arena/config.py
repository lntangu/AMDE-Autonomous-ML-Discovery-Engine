"""Strict YAML/JSON configuration parsing and validation for AMDE Championship Arena."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .protocol import ARENA_PROTOCOL_VERSION, BudgetProtocol, ChampionshipType


class ArenaConfigError(ValueError):
    """Raised when an Arena experiment or suite configuration fails validation."""


def load_structured_file(path: str | Path) -> dict[str, Any]:
    """Load a YAML or JSON mapping strictly without executing unsafe tags."""
    src = Path(path)
    if not src.is_file():
        raise ArenaConfigError(f"Configuration file not found: {src}")
    text = src.read_text(encoding="utf-8")
    suffix = src.suffix.lower()
    if suffix in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise ArenaConfigError(
                f"PyYAML is required to load YAML file {src}; install `amde-automl[arena]`."
            ) from exc
        loaded = yaml.safe_load(text)
    else:
        loaded = json.loads(text)
    if not isinstance(loaded, dict):
        raise ArenaConfigError(f"Expected top-level mapping in {src}, got {type(loaded).__name__}")
    return loaded


@dataclass(frozen=True)
class ArenaRunConfig:
    """Validated execution configuration for one Championship Arena run."""

    championship: ChampionshipType
    suite: str
    seeds: tuple[int, ...]
    budget_protocol: BudgetProtocol
    max_evals: int = 12
    time_budget_s: float = 15.0
    max_workers: int = 2
    max_memory_mb: float = 2048.0
    timeout_per_task_s: float = 45.0
    hardware_track: str = "cpu_only"
    official: bool = False
    use_docker: bool = False
    protocol_version: str = ARENA_PROTOCOL_VERSION
    entrants: tuple[str, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "ArenaRunConfig":
        try:
            champ = ChampionshipType(str(raw["championship"]))
        except Exception as exc:
            raise ArenaConfigError(f"Invalid or missing championship: {raw.get('championship')!r}") from exc

        suite = str(raw.get("suite", "smoke")).strip()
        if not suite:
            raise ArenaConfigError("suite must be non-empty")

        raw_seeds = raw.get("seeds")
        if raw_seeds is None and "seed" in raw:
            raw_seeds = [raw["seed"]]
        if not isinstance(raw_seeds, Sequence) or isinstance(raw_seeds, (str, bytes)) or not raw_seeds:
            raise ArenaConfigError("seeds must be a non-empty list of integers")
        seeds = tuple(int(s) for s in raw_seeds)
        if len(set(seeds)) != len(seeds):
            raise ArenaConfigError(f"Duplicate seeds are forbidden: {seeds}")
        if any(s < 0 or s > 2**31 - 1 for s in seeds):
            raise ArenaConfigError(f"Seed out of non-negative 32-bit range: {seeds}")

        default_bp = (
            BudgetProtocol.SAMPLE_EFFICIENCY
            if champ == ChampionshipType.DISCOVERY
            else BudgetProtocol.EVALUATION_BUDGET
        )
        try:
            bp = BudgetProtocol(str(raw.get("budget_protocol", default_bp.value)))
        except Exception as exc:
            raise ArenaConfigError(f"Invalid budget_protocol: {raw.get('budget_protocol')!r}") from exc

        max_evals = int(raw.get("max_evals", 12))
        time_budget_s = float(raw.get("time_budget_s", 15.0))
        max_workers = int(raw.get("max_workers", 2))
        max_memory_mb = float(raw.get("max_memory_mb", 2048.0))
        timeout_per_task_s = float(raw.get("timeout_per_task_s", 45.0))
        if max_evals < 1 or time_budget_s <= 0.0 or max_workers < 1 or max_memory_mb < 128.0 or timeout_per_task_s <= 0.0:
            raise ArenaConfigError("Resource and budget limits must be strictly positive (RAM >= 128 MiB).")

        protocol_version = str(raw.get("protocol_version", ARENA_PROTOCOL_VERSION))
        if protocol_version != ARENA_PROTOCOL_VERSION:
            raise ArenaConfigError(
                f"Protocol version mismatch: config={protocol_version!r} expected={ARENA_PROTOCOL_VERSION!r}"
            )

        entrants = tuple(str(e) for e in raw.get("entrants", ()))
        return cls(
            championship=champ,
            suite=suite,
            seeds=seeds,
            budget_protocol=bp,
            max_evals=max_evals,
            time_budget_s=time_budget_s,
            max_workers=max_workers,
            max_memory_mb=max_memory_mb,
            timeout_per_task_s=timeout_per_task_s,
            hardware_track=str(raw.get("hardware_track", "cpu_only")),
            official=bool(raw.get("official", False)),
            use_docker=bool(raw.get("use_docker", False)),
            protocol_version=protocol_version,
            entrants=entrants,
            extra=dict(raw.get("extra", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "championship": self.championship.value,
            "suite": self.suite,
            "seeds": list(self.seeds),
            "budget_protocol": self.budget_protocol.value,
            "max_evals": self.max_evals,
            "time_budget_s": self.time_budget_s,
            "max_workers": self.max_workers,
            "max_memory_mb": self.max_memory_mb,
            "timeout_per_task_s": self.timeout_per_task_s,
            "hardware_track": self.hardware_track,
            "official": self.official,
            "use_docker": self.use_docker,
            "protocol_version": self.protocol_version,
            "entrants": list(self.entrants),
            "extra": self.extra,
        }
