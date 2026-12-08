"""Extensible entrant registry with honest live compatibility & installation probing."""

from __future__ import annotations

import importlib
import importlib.metadata
import os
from dataclasses import dataclass, field
from typing import Any, Optional

from .protocol import ChampionshipType, DiscoveryCategory, EntrantCategory, EntrantStatus


AUDIT_DATE = "2026-12-08"


@dataclass(frozen=True)
class EntrantSpec:
    """Metadata and compatibility descriptor for an Arena competitor."""

    entrant_id: str
    display_name: str
    championship: ChampionshipType
    category: EntrantCategory
    source_url: str
    license_spdx: str
    package_name: Optional[str] = None
    builtin: bool = False
    supports_gpu: bool = False
    discovery_category: Optional[DiscoveryCategory] = None
    notes: str = ""
    adapter_class: Optional[str] = None
    audit_date: str = AUDIT_DATE

    def probe_status(self) -> dict[str, Any]:
        """Inspect actual runtime availability without fabricating capabilities."""
        if self.builtin:
            status = EntrantStatus.VERIFIED_LOCAL
            version = _pkg_version("amde-automl") or "6.0.0b1"
            detail = "Built into local AMDE repository."
            return {
                "entrant_id": self.entrant_id,
                "display_name": self.display_name,
                "championship": self.championship.value,
                "category": self.category.value,
                "discovery_category": self.discovery_category.value if self.discovery_category else None,
                "status": status.value,
                "installed_version": version,
                "license": self.license_spdx,
                "source_url": self.source_url,
                "supports_gpu": self.supports_gpu,
                "audit_date": self.audit_date,
                "detail": detail,
                "notes": self.notes,
            }

        if not self.package_name:
            return {
                "entrant_id": self.entrant_id,
                "display_name": self.display_name,
                "championship": self.championship.value,
                "category": self.category.value,
                "discovery_category": self.discovery_category.value if self.discovery_category else None,
                "status": EntrantStatus.PAPER_REFERENCE_ONLY.value,
                "installed_version": None,
                "license": self.license_spdx,
                "source_url": self.source_url,
                "supports_gpu": self.supports_gpu,
                "audit_date": self.audit_date,
                "detail": "No reproducible public standalone execution package available.",
                "notes": self.notes,
            }

        if self.entrant_id == "h2o_automl":
            # Requires JVM in addition to Python package
            ver = _pkg_version("h2o")
            if ver is None:
                return _probe_dict(self, EntrantStatus.NOT_INSTALLED, None, "Optional package `h2o` not installed.")
            return _probe_dict(self, EntrantStatus.VERIFIED_LOCAL, ver, "Installed (requires Java runtime on run).")

        ver = _pkg_version(self.package_name)
        if ver is None:
            return _probe_dict(
                self,
                EntrantStatus.NOT_INSTALLED,
                None,
                f"Optional package `{self.package_name}` is not installed in this environment.",
            )

        mod_aliases = {
            "scikit-learn": "sklearn",
            "auto-sklearn": "autosklearn",
            "autogluon.tabular": "autogluon.tabular",
        }
        mod_name = mod_aliases.get(self.package_name, self.package_name.replace("-", "_").split(".")[0])
        try:
            importlib.import_module(mod_name)
            return _probe_dict(
                self,
                EntrantStatus.VERIFIED_LOCAL,
                ver,
                f"Import verified locally (`{self.package_name}=={ver}`).",
            )
        except Exception as exc:
            return _probe_dict(
                self,
                EntrantStatus.INCOMPATIBLE,
                ver,
                f"Package `{self.package_name}=={ver}` installed but failed import: {type(exc).__name__}: {exc}",
            )


def _pkg_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _probe_dict(spec: EntrantSpec, status: EntrantStatus, version: Optional[str], detail: str) -> dict[str, Any]:
    return {
        "entrant_id": spec.entrant_id,
        "display_name": spec.display_name,
        "championship": spec.championship.value,
        "category": spec.category.value,
        "discovery_category": spec.discovery_category.value if spec.discovery_category else None,
        "status": status.value,
        "installed_version": version,
        "license": spec.license_spdx,
        "source_url": spec.source_url,
        "supports_gpu": spec.supports_gpu,
        "audit_date": spec.audit_date,
        "detail": detail,
        "notes": spec.notes,
    }


DEFAULT_ENTRANTS: tuple[EntrantSpec, ...] = (
    # --- Championship 01: Complete AutoML Systems ---
    EntrantSpec(
        entrant_id="amde_v5_classifier",
        display_name="AMDE v5.x (AMDEClassifier / Super Learner)",
        championship=ChampionshipType.AUTOML,
        category=EntrantCategory.AUTOML_SYSTEM,
        source_url="https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine",
        license_spdx="MIT",
        builtin=True,
        notes="Production AMDE4Engine + DynamicStackingEnsemble baseline.",
    ),
    EntrantSpec(
        entrant_id="flaml_automl",
        display_name="FLAML AutoML",
        championship=ChampionshipType.AUTOML,
        category=EntrantCategory.AUTOML_SYSTEM,
        source_url="https://github.com/microsoft/FLAML",
        license_spdx="MIT",
        package_name="flaml",
        notes="Microsoft FLAML cost-frugal hyperparameter & estimator AutoML.",
    ),
    EntrantSpec(
        entrant_id="autogluon_tabular",
        display_name="AutoGluon Tabular",
        championship=ChampionshipType.AUTOML,
        category=EntrantCategory.AUTOML_SYSTEM,
        source_url="https://github.com/autogluon/autogluon",
        license_spdx="Apache-2.0",
        package_name="autogluon.tabular",
        supports_gpu=True,
        notes="Multi-layer stacking + bagging AutoML (1.4.0-1.6.x series; install separately in compatible venv).",
    ),
    EntrantSpec(
        entrant_id="auto_sklearn",
        display_name="auto-sklearn",
        championship=ChampionshipType.AUTOML,
        category=EntrantCategory.AUTOML_SYSTEM,
        source_url="https://github.com/automl/auto-sklearn",
        license_spdx="BSD-3-Clause",
        package_name="autosklearn",
        notes="Linux-only legacy Bayesian meta-learning AutoML; typically requires Python <= 3.10/3.11 + SWIG.",
    ),
    EntrantSpec(
        entrant_id="h2o_automl",
        display_name="H2O AutoML",
        championship=ChampionshipType.AUTOML,
        category=EntrantCategory.AUTOML_SYSTEM,
        source_url="https://github.com/h2oai/h2o-3",
        license_spdx="Apache-2.0",
        package_name="h2o",
        notes="JVM-backed distributed AutoML.",
    ),
    EntrantSpec(
        entrant_id="tpot_automl",
        display_name="TPOT",
        championship=ChampionshipType.AUTOML,
        category=EntrantCategory.AUTOML_SYSTEM,
        source_url="https://github.com/EpistasisLab/tpot",
        license_spdx="LGPL-3.0",
        package_name="tpot",
        notes="Genetic programming scikit-learn pipeline optimizer.",
    ),
    # --- Championship 01: Model-Only Entrants ---
    EntrantSpec(
        entrant_id="lightgbm_model",
        display_name="LightGBM",
        championship=ChampionshipType.AUTOML,
        category=EntrantCategory.MODEL_ONLY,
        source_url="https://github.com/microsoft/LightGBM",
        license_spdx="MIT",
        package_name="lightgbm",
        notes="Single tuned/default GBDT model track (never mixed with full AutoML systems).",
    ),
    EntrantSpec(
        entrant_id="xgboost_model",
        display_name="XGBoost",
        championship=ChampionshipType.AUTOML,
        category=EntrantCategory.MODEL_ONLY,
        source_url="https://github.com/dmlc/xgboost",
        license_spdx="Apache-2.0",
        package_name="xgboost",
        supports_gpu=True,
        notes="Single tuned/default XGBoost hist model track.",
    ),
    EntrantSpec(
        entrant_id="catboost_model",
        display_name="CatBoost",
        championship=ChampionshipType.AUTOML,
        category=EntrantCategory.MODEL_ONLY,
        source_url="https://github.com/catboost/catboost",
        license_spdx="Apache-2.0",
        package_name="catboost",
        supports_gpu=True,
        notes="Single tuned/default oblivious-tree CatBoost track.",
    ),
    EntrantSpec(
        entrant_id="random_forest_model",
        display_name="Random Forest (scikit-learn)",
        championship=ChampionshipType.AUTOML,
        category=EntrantCategory.MODEL_ONLY,
        source_url="https://github.com/scikit-learn/scikit-learn",
        license_spdx="BSD-3-Clause",
        package_name="scikit-learn",
    ),
    EntrantSpec(
        entrant_id="extra_trees_model",
        display_name="Extra Trees (scikit-learn)",
        championship=ChampionshipType.AUTOML,
        category=EntrantCategory.MODEL_ONLY,
        source_url="https://github.com/scikit-learn/scikit-learn",
        license_spdx="BSD-3-Clause",
        package_name="scikit-learn",
    ),
    EntrantSpec(
        entrant_id="hist_gbdt_model",
        display_name="HistGradientBoosting (scikit-learn)",
        championship=ChampionshipType.AUTOML,
        category=EntrantCategory.MODEL_ONLY,
        source_url="https://github.com/scikit-learn/scikit-learn",
        license_spdx="BSD-3-Clause",
        package_name="scikit-learn",
    ),
    EntrantSpec(
        entrant_id="mlp_sklearn_model",
        display_name="Neural MLP (scikit-learn)",
        championship=ChampionshipType.AUTOML,
        category=EntrantCategory.MODEL_ONLY,
        source_url="https://github.com/scikit-learn/scikit-learn",
        license_spdx="BSD-3-Clause",
        package_name="scikit-learn",
    ),
    EntrantSpec(
        entrant_id="tabm_model",
        display_name="TabM",
        championship=ChampionshipType.AUTOML,
        category=EntrantCategory.MODEL_ONLY,
        source_url="https://github.com/yandex-research/tabm",
        license_spdx="Apache-2.0",
        package_name="tabm",
        supports_gpu=True,
        notes="Parameter-efficient MLP ensemble.",
    ),
    EntrantSpec(
        entrant_id="realmlp_pytabkit",
        display_name="RealMLP (PyTabKit)",
        championship=ChampionshipType.AUTOML,
        category=EntrantCategory.MODEL_ONLY,
        source_url="https://github.com/dholzmueller/pytabkit",
        license_spdx="Apache-2.0",
        package_name="pytabkit",
        supports_gpu=True,
        notes="Pre-tuned tabular MLP baseline.",
    ),
    # --- Championship 01: Tabular Foundation Models ---
    EntrantSpec(
        entrant_id="tabpfn_fm",
        display_name="TabPFN",
        championship=ChampionshipType.AUTOML,
        category=EntrantCategory.FOUNDATION_MODEL,
        source_url="https://github.com/PriorLabs/TabPFN",
        license_spdx="Apache-2.0 (code; Prior Labs weight license terms apply)",
        package_name="tabpfn",
        supports_gpu=True,
        notes="Pretrained prior-data fitted network; check model-weight license before redistribution.",
    ),
    EntrantSpec(
        entrant_id="tabicl_fm",
        display_name="TabICL",
        championship=ChampionshipType.AUTOML,
        category=EntrantCategory.FOUNDATION_MODEL,
        source_url="https://github.com/soda-inria/tabicl",
        license_spdx="BSD-3-Clause (verify repo checkpoint license)",
        package_name="tabicl",
        supports_gpu=True,
        notes="In-context learning tabular foundation model.",
    ),
    # --- Championship 02: Discovery Systems (Model-Free / Internal) ---
    EntrantSpec(
        entrant_id="amde_v6_full",
        display_name="AMDE v6 Full SE-QDM",
        championship=ChampionshipType.DISCOVERY,
        category=EntrantCategory.DISCOVERY_SYSTEM,
        discovery_category=DiscoveryCategory.MODEL_FREE,
        source_url="https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine",
        license_spdx="MIT",
        builtin=True,
    ),
    EntrantSpec(
        entrant_id="amde_v6_no_motifs",
        display_name="AMDE v6 Ablation (No Motifs)",
        championship=ChampionshipType.DISCOVERY,
        category=EntrantCategory.DISCOVERY_SYSTEM,
        discovery_category=DiscoveryCategory.MODEL_FREE,
        source_url="https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine",
        license_spdx="MIT",
        builtin=True,
    ),
    EntrantSpec(
        entrant_id="amde_v6_no_egraph",
        display_name="AMDE v6 Ablation (No E-Graph)",
        championship=ChampionshipType.DISCOVERY,
        category=EntrantCategory.DISCOVERY_SYSTEM,
        discovery_category=DiscoveryCategory.MODEL_FREE,
        source_url="https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine",
        license_spdx="MIT",
        builtin=True,
    ),
    EntrantSpec(
        entrant_id="amde_v6_no_behavioral_dedup",
        display_name="AMDE v6 Ablation (No Behavioral Dedup)",
        championship=ChampionshipType.DISCOVERY,
        category=EntrantCategory.DISCOVERY_SYSTEM,
        discovery_category=DiscoveryCategory.MODEL_FREE,
        source_url="https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine",
        license_spdx="MIT",
        builtin=True,
    ),
    EntrantSpec(
        entrant_id="random_search_discovery",
        display_name="Random Search (Equal Budget)",
        championship=ChampionshipType.DISCOVERY,
        category=EntrantCategory.DISCOVERY_SYSTEM,
        discovery_category=DiscoveryCategory.MODEL_FREE,
        source_url="https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine",
        license_spdx="MIT",
        builtin=True,
    ),
    EntrantSpec(
        entrant_id="standard_gp_discovery",
        display_name="Standard Genetic Programming",
        championship=ChampionshipType.DISCOVERY,
        category=EntrantCategory.DISCOVERY_SYSTEM,
        discovery_category=DiscoveryCategory.MODEL_FREE,
        source_url="https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine",
        license_spdx="MIT",
        builtin=True,
    ),
    EntrantSpec(
        entrant_id="regularized_evolution_discovery",
        display_name="Regularized Evolution (Lion-Style)",
        championship=ChampionshipType.DISCOVERY,
        category=EntrantCategory.DISCOVERY_SYSTEM,
        discovery_category=DiscoveryCategory.MODEL_FREE,
        source_url="https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine",
        license_spdx="MIT",
        builtin=True,
    ),
    EntrantSpec(
        entrant_id="optuna_tpe_discovery",
        display_name="Optuna TPE AlgIR Search",
        championship=ChampionshipType.DISCOVERY,
        category=EntrantCategory.DISCOVERY_SYSTEM,
        discovery_category=DiscoveryCategory.MODEL_FREE,
        source_url="https://github.com/optuna/optuna",
        license_spdx="MIT",
        package_name="optuna",
        notes="Uses Optuna TPESampler over bounded AlgIR rule structural tokens.",
    ),
    # --- Championship 02: External Discovery Systems ---
    EntrantSpec(
        entrant_id="openevolve",
        display_name="OpenEvolve",
        championship=ChampionshipType.DISCOVERY,
        category=EntrantCategory.DISCOVERY_SYSTEM,
        discovery_category=DiscoveryCategory.LLM_BYOM,
        source_url="https://github.com/algorithmicsuperintelligence/openevolve",
        license_spdx="Apache-2.0",
        package_name="openevolve",
        notes="Open-source AlphaEvolve-style LLM evolutionary coding engine (requires LLM API access).",
    ),
    EntrantSpec(
        entrant_id="shinkaevolve",
        display_name="ShinkaEvolve",
        championship=ChampionshipType.DISCOVERY,
        category=EntrantCategory.DISCOVERY_SYSTEM,
        discovery_category=DiscoveryCategory.LLM_BYOM,
        source_url="https://github.com/SakanaAI/ShinkaEvolve",
        license_spdx="Apache-2.0",
        package_name="shinkaevolve",
        notes="Sakana AI sample-efficient open-ended LLM program evolution.",
    ),
    EntrantSpec(
        entrant_id="codeevolve",
        display_name="CodeEvolve",
        championship=ChampionshipType.DISCOVERY,
        category=EntrantCategory.DISCOVERY_SYSTEM,
        discovery_category=DiscoveryCategory.LLM_BYOM,
        source_url="https://github.com/inter-co/science-codeevolve",
        license_spdx="Apache-2.0",
        package_name="codeevolve",
        notes="LLM evolutionary code discovery with islands/prompt strategies.",
    ),
    EntrantSpec(
        entrant_id="eoh",
        display_name="Evolution of Heuristics (EoH)",
        championship=ChampionshipType.DISCOVERY,
        category=EntrantCategory.DISCOVERY_SYSTEM,
        discovery_category=DiscoveryCategory.LLM_BYOM,
        source_url="https://github.com/FeiLiu36/EoH",
        license_spdx="MIT",
        package_name="eoh",
        notes="LLM + evolutionary heuristic search framework.",
    ),
    EntrantSpec(
        entrant_id="funsearch",
        display_name="FunSearch",
        championship=ChampionshipType.DISCOVERY,
        category=EntrantCategory.DISCOVERY_SYSTEM,
        discovery_category=DiscoveryCategory.LLM_BYOM,
        source_url="https://github.com/google-deepmind/funsearch",
        license_spdx="Apache-2.0",
        notes="DeepMind reference implementation; requires external LLM inference endpoint wiring.",
    ),
    EntrantSpec(
        entrant_id="alphaevolve_ref",
        display_name="AlphaEvolve (Reference Only)",
        championship=ChampionshipType.DISCOVERY,
        category=EntrantCategory.DISCOVERY_SYSTEM,
        discovery_category=DiscoveryCategory.LLM_BYOM,
        source_url="https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/",
        license_spdx="Proprietary / Reference Materials",
        notes="Closed system without reproducible public CLI execution; reference comparisons only.",
    ),
)


class EntrantRegistry:
    """Registry managing built-in and submitted Arena competitors."""

    def __init__(self, specs: Optional[list[EntrantSpec]] = None) -> None:
        self._specs: dict[str, EntrantSpec] = {
            s.entrant_id: s for s in (specs if specs is not None else DEFAULT_ENTRANTS)
        }

    def register(self, spec: EntrantSpec) -> None:
        if spec.entrant_id in self._specs:
            raise ValueError(f"Duplicate entrant_id registration rejected: {spec.entrant_id!r}")
        self._specs[spec.entrant_id] = spec

    def get(self, entrant_id: str) -> EntrantSpec:
        if entrant_id not in self._specs:
            raise KeyError(f"Unknown entrant_id: {entrant_id!r}")
        return self._specs[entrant_id]

    def list_entrants(
        self,
        *,
        championship: Optional[ChampionshipType] = None,
        category: Optional[EntrantCategory] = None,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for spec in self._specs.values():
            if championship is not None and spec.championship != championship:
                continue
            if category is not None and spec.category != category:
                continue
            out.append(spec.probe_status())
        return out
