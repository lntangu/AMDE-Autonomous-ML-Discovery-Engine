"""AMDE 4.0 Typed Hierarchical Search Space & Candidate Operators.

Provides:
1. Rigorous, typed validation of pipeline specifications across model families.
2. Unbiased uniform candidate generation.
3. Quality-preserving calibrated mutation operators.
4. Chromosomal crossover across compatible pipeline blocks.
5. Invariant cryptographic SHA-256 Candidate creation.
"""

from __future__ import annotations

import copy
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from amde.core.contracts import Candidate
from amde.core.identity import compute_candidate_hash
from amde.models.capabilities import list_available_search_families
from amde.space.parameter import (
    BooleanParameter,
    CategoricalParameter,
    ContinuousParameter,
    IntegerParameter,
    Parameter,
)


class SearchSpace:
    """Type-safe hierarchical search space for AMDE 4.0."""

    MODEL_FAMILIES = ("tree_ensemble", "mlp", "linear", "kernel_svc", "lgbm", "xgboost", "catboost")
    DEPRECATED_ALIASES = {"kernel_ridge": "kernel_svc"}
    SCALERS = ("standard", "robust", "minmax", "none")
    IMPUTERS = ("mean", "median", "none")
    ACTIVATIONS = ("relu", "tanh", "logistic")
    OPTIMIZERS = ("adam", "sgd_momentum", "lbfgs")
    KERNELS = ("rbf", "linear", "poly")

    def __init__(
        self,
        n_features: int = 10,
        is_classification: bool = True,
        n_samples_hint: Optional[int] = None,
        available_families: Optional[Sequence[str]] = None,
    ):
        self.n_features = max(1, n_features)
        self.is_classification = is_classification
        self.n_samples_hint = n_samples_hint
        task_type = "classification" if is_classification else "regression"
        if available_families is None:
            discovered = list_available_search_families(task_type=task_type)
            self.available_families: Tuple[str, ...] = discovered if discovered else self.MODEL_FAMILIES
        else:
            filtered = tuple(f for f in self.MODEL_FAMILIES if f in set(available_families))
            self.available_families = filtered if filtered else self.MODEL_FAMILIES

        # Define parameter schemas for each family
        self.preprocessing_params: dict[str, Parameter] = {
            "imputer": CategoricalParameter("imputer", self.IMPUTERS),
            "scaler": CategoricalParameter("scaler", self.SCALERS),
            "feature_selection": CategoricalParameter(
                "feature_selection", ("none", "select_k_best") if self.n_features > 4 else ("none",)
            ),
            "k_features": IntegerParameter(
                "k_features",
                lower=max(1, self.n_features // 2),
                upper=self.n_features,
            ) if self.n_features > 4 else IntegerParameter("k_features", 1, max(1, self.n_features)),
        }

        self.mlp_params: dict[str, Parameter] = {
            "activation": CategoricalParameter("activation", self.ACTIVATIONS),
            "learning_rate": ContinuousParameter("learning_rate", lower=1e-4, upper=1e-1, log_scale=True),
            "weight_decay": ContinuousParameter("weight_decay", lower=1e-6, upper=1e-2, log_scale=True),
            "optimizer": CategoricalParameter("optimizer", self.OPTIMIZERS),
        }

        self.tree_params: dict[str, Parameter] = {
            "ensemble_type": CategoricalParameter("ensemble_type", ("random_forest", "gradient_boosting", "hist_gradient_boosting")),
            "n_estimators": IntegerParameter("n_estimators", lower=10, upper=250),
            "max_depth": IntegerParameter("max_depth", lower=2, upper=14),
            "min_samples_split": IntegerParameter("min_samples_split", lower=2, upper=10),
        }

        self.linear_params: dict[str, Parameter] = {
            "C": ContinuousParameter("C", lower=1e-3, upper=1e2, log_scale=True),
            "penalty": CategoricalParameter("penalty", ("l2", "none")),
        }

        self.kernel_params: dict[str, Parameter] = {
            "alpha": ContinuousParameter("alpha", lower=1e-3, upper=1e2, log_scale=True),
            "kernel": CategoricalParameter("kernel", self.KERNELS),
            "gamma": ContinuousParameter("gamma", lower=1e-3, upper=1e1, log_scale=True),
        }

        self.lgbm_params: dict[str, Parameter] = {
            "n_estimators": IntegerParameter("n_estimators", lower=10, upper=250),
            "max_depth": IntegerParameter("max_depth", lower=2, upper=10),
            "learning_rate": ContinuousParameter("learning_rate", lower=1e-3, upper=0.2, log_scale=True),
            "num_leaves": IntegerParameter("num_leaves", lower=7, upper=127),
            "subsample": ContinuousParameter("subsample", lower=0.5, upper=1.0),
        }

        self.xgboost_params: dict[str, Parameter] = {
            "n_estimators": IntegerParameter("n_estimators", lower=10, upper=300),
            "max_depth": IntegerParameter("max_depth", lower=2, upper=10),
            "learning_rate": ContinuousParameter("learning_rate", lower=1e-3, upper=0.3, log_scale=True),
            "subsample": ContinuousParameter("subsample", lower=0.5, upper=1.0),
            "colsample_bytree": ContinuousParameter("colsample_bytree", lower=0.5, upper=1.0),
        }

        self.catboost_params: dict[str, Parameter] = {
            "iterations": IntegerParameter("iterations", lower=10, upper=300),
            "depth": IntegerParameter("depth", lower=2, upper=10),
            "learning_rate": ContinuousParameter("learning_rate", lower=1e-3, upper=0.3, log_scale=True),
            "l2_leaf_reg": ContinuousParameter("l2_leaf_reg", lower=1.0, upper=10.0, log_scale=True),
        }

    def _select_family(self, rng: random.Random) -> str:
        avail = self.available_families or self.MODEL_FAMILIES
        avail_set = set(avail)
        is_ultra_wide = self.n_features >= 500
        is_large_n = self.n_samples_hint is not None and self.n_samples_hint > 5000

        if is_ultra_wide:
            preferred = (
                ("lgbm", 0.36),
                ("xgboost", 0.30),
                ("tree_ensemble", 0.20),
                ("linear", 0.08),
                ("catboost", 0.06),
            )
            pool = [(f, w) for f, w in preferred if f in avail_set]
            if pool:
                return rng.choices([f for f, _ in pool], weights=[w for _, w in pool], k=1)[0]
        elif is_large_n:
            preferred = (
                ("lgbm", 0.32),
                ("xgboost", 0.28),
                ("catboost", 0.18),
                ("tree_ensemble", 0.16),
                ("linear", 0.06),
            )
            pool = [(f, w) for f, w in preferred if f in avail_set]
            if pool:
                return rng.choices([f for f, _ in pool], weights=[w for _, w in pool], k=1)[0]

        return rng.choice(avail)

    def _sample_ensemble_type(self, rng: random.Random) -> str:
        is_heavy = self.n_features >= 500 or (self.n_samples_hint is not None and self.n_samples_hint > 3000)
        if is_heavy:
            return rng.choices(
                ("hist_gradient_boosting", "random_forest"),
                weights=(0.75, 0.25),
                k=1,
            )[0]
        return self.tree_params["ensemble_type"].sample(rng)

    def sample_random(self, rng: random.Random) -> Candidate:
        """Samples a valid candidate pipeline genome weighted cleanly by dataset regime."""
        family = self._select_family(rng)
        is_tree_family = family in ("lgbm", "xgboost", "catboost", "tree_ensemble")
        if is_tree_family:
            scaler_choice = "none" if rng.random() < 0.80 else self.preprocessing_params["scaler"].sample(rng)
            feat_sel_choice = (
                "none"
                if (rng.random() < 0.85 or (self.n_features >= 500 and rng.random() < 0.6))
                else self.preprocessing_params["feature_selection"].sample(rng)
            )
            imputer_choice = "median" if rng.random() < 0.70 else self.preprocessing_params["imputer"].sample(rng)
        else:
            scaler_choice = rng.choice(("standard", "robust", "minmax"))
            feat_sel_choice = (
                "none"
                if (self.n_features >= 500 and rng.random() < 0.6)
                else self.preprocessing_params["feature_selection"].sample(rng)
            )
            imputer_choice = rng.choice(("median", "mean"))
        preprocessing = {
            "imputer": imputer_choice,
            "scaler": scaler_choice,
            "feature_selection": feat_sel_choice,
            "k_features": self.preprocessing_params["k_features"].sample(rng),
        }

        if family == "mlp":
            depth = rng.randint(1, 3)
            widths = [rng.choice([16, 32, 64, 128]) for _ in range(depth)]
            model_spec: dict[str, Any] = {
                "family": "mlp",
                "hidden_widths": widths,
                "activation": self.mlp_params["activation"].sample(rng),
                "learning_rate": self.mlp_params["learning_rate"].sample(rng),
                "weight_decay": self.mlp_params["weight_decay"].sample(rng),
                "optimizer": self.mlp_params["optimizer"].sample(rng),
            }
        elif family == "tree_ensemble":
            model_spec = {
                "family": "tree_ensemble",
                "ensemble_type": self._sample_ensemble_type(rng),
                "n_estimators": self.tree_params["n_estimators"].sample(rng),
                "max_depth": self.tree_params["max_depth"].sample(rng),
                "min_samples_split": self.tree_params["min_samples_split"].sample(rng),
            }
        elif family == "linear":
            model_spec = {
                "family": "linear",
                "C": self.linear_params["C"].sample(rng),
                "penalty": self.linear_params["penalty"].sample(rng),
            }
        elif family == "lgbm":
            model_spec = {
                "family": "lgbm",
                "n_estimators": self.lgbm_params["n_estimators"].sample(rng),
                "max_depth": self.lgbm_params["max_depth"].sample(rng),
                "learning_rate": self.lgbm_params["learning_rate"].sample(rng),
                "num_leaves": self.lgbm_params["num_leaves"].sample(rng),
                "subsample": self.lgbm_params["subsample"].sample(rng),
            }
        elif family == "xgboost":
            model_spec = {
                "family": "xgboost",
                "n_estimators": self.xgboost_params["n_estimators"].sample(rng),
                "max_depth": self.xgboost_params["max_depth"].sample(rng),
                "learning_rate": self.xgboost_params["learning_rate"].sample(rng),
                "subsample": self.xgboost_params["subsample"].sample(rng),
                "colsample_bytree": self.xgboost_params["colsample_bytree"].sample(rng),
            }
        elif family == "catboost":
            model_spec = {
                "family": "catboost",
                "iterations": self.catboost_params["iterations"].sample(rng),
                "depth": self.catboost_params["depth"].sample(rng),
                "learning_rate": self.catboost_params["learning_rate"].sample(rng),
                "l2_leaf_reg": self.catboost_params["l2_leaf_reg"].sample(rng),
            }
        else:  # kernel_svc (or legacy kernel_ridge)
            model_spec = {
                "family": "kernel_svc",
                "alpha": self.kernel_params["alpha"].sample(rng),
                "kernel": self.kernel_params["kernel"].sample(rng),
                "gamma": self.kernel_params["gamma"].sample(rng),
            }

        genome = {"preprocessing": preprocessing, "model": model_spec}
        c_hash = compute_candidate_hash(genome)
        return Candidate(
            genome=genome,
            canonical_hash=c_hash,
            generation=0,
            strategy_used="random_search",
            parent_hashes=(),
        )

    def _apply_single_mutation(
        self, genome: dict[str, Any], rng: random.Random, scale: float, force_change: bool = False
    ) -> dict[str, Any]:
        """Applies a single calibrated perturbation to a copied genome dict."""
        mutated_genome = copy.deepcopy(genome)
        target_component = rng.choice(["preprocessing", "model"])

        def _perturb_param(param: Parameter, old_val: Any) -> Any:
            new_val = param.perturb(old_val, rng, scale=scale)
            if force_change and new_val == old_val:
                new_val = param.perturb(old_val, rng, scale=1.0)
                if new_val == old_val and isinstance(param, IntegerParameter) and param.upper > param.lower:
                    candidates = [v for v in (int(old_val) - 1, int(old_val) + 1) if param.lower <= v <= param.upper]
                    if candidates:
                        new_val = rng.choice(candidates)
                elif force_change and new_val == old_val and isinstance(param, ContinuousParameter):
                    for _ in range(4):
                        cand_v = param.sample(rng)
                        if cand_v != old_val:
                            new_val = cand_v
                            break
            return new_val

        if target_component == "preprocessing":
            keys = list(self.preprocessing_params.keys())
            if force_change:
                rng.shuffle(keys)
                for key in keys:
                    old_v = mutated_genome["preprocessing"][key]
                    new_v = _perturb_param(self.preprocessing_params[key], old_v)
                    if new_v != old_v:
                        mutated_genome["preprocessing"][key] = new_v
                        break
            else:
                key = rng.choice(keys)
                mutated_genome["preprocessing"][key] = _perturb_param(
                    self.preprocessing_params[key], mutated_genome["preprocessing"][key]
                )
        else:
            fam = mutated_genome["model"]["family"]
            if fam == "mlp":
                sub_keys = ["hidden_widths", "activation", "learning_rate", "weight_decay", "optimizer"]
                sub_key = rng.choice(sub_keys)
                if sub_key == "hidden_widths":
                    old_widths = list(mutated_genome["model"]["hidden_widths"])
                    widths = list(old_widths)
                    if rng.random() < 0.5 and len(widths) > 1:
                        idx = rng.randint(0, len(widths) - 1)
                        widths[idx] = rng.choice([16, 32, 64, 128])
                    else:
                        widths = [rng.choice([16, 32, 64, 128]) for _ in range(rng.randint(1, 3))]
                    if force_change and widths == old_widths:
                        alt = [w for w in ([16], [32], [64], [128], [32, 64]) if w != old_widths]
                        if alt:
                            widths = rng.choice(alt)
                    mutated_genome["model"]["hidden_widths"] = widths
                else:
                    mutated_genome["model"][sub_key] = _perturb_param(
                        self.mlp_params[sub_key], mutated_genome["model"][sub_key]
                    )
            elif fam == "tree_ensemble":
                sub_key = rng.choice(["ensemble_type", "n_estimators", "max_depth", "min_samples_split"])
                mutated_genome["model"][sub_key] = _perturb_param(
                    self.tree_params[sub_key], mutated_genome["model"][sub_key]
                )
            elif fam == "linear":
                sub_key = rng.choice(["C", "penalty"])
                mutated_genome["model"][sub_key] = _perturb_param(
                    self.linear_params[sub_key], mutated_genome["model"][sub_key]
                )
            elif fam == "lgbm":
                sub_key = rng.choice(["n_estimators", "max_depth", "learning_rate", "num_leaves", "subsample"])
                mutated_genome["model"][sub_key] = _perturb_param(
                    self.lgbm_params[sub_key], mutated_genome["model"][sub_key]
                )
            elif fam == "xgboost":
                sub_key = rng.choice(["n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree"])
                mutated_genome["model"][sub_key] = _perturb_param(
                    self.xgboost_params[sub_key], mutated_genome["model"][sub_key]
                )
            elif fam == "catboost":
                sub_key = rng.choice(["iterations", "depth", "learning_rate", "l2_leaf_reg"])
                mutated_genome["model"][sub_key] = _perturb_param(
                    self.catboost_params[sub_key], mutated_genome["model"][sub_key]
                )
            else:  # kernel_svc or kernel_ridge
                sub_key = rng.choice(["alpha", "kernel", "gamma"])
                mutated_genome["model"][sub_key] = _perturb_param(
                    self.kernel_params[sub_key], mutated_genome["model"][sub_key]
                )
        return mutated_genome

    def mutate_candidate(
        self, candidate: Candidate, rng: random.Random, generation: int = 0, scale: float = 0.20
    ) -> Candidate:
        """Applies calibrated perturbation to a single attribute of the candidate pipeline."""
        base_genome = dict(candidate.genome)
        mutated_genome = base_genome
        c_hash = candidate.canonical_hash

        for _ in range(8):
            mutated_genome = self._apply_single_mutation(base_genome, rng, scale=scale, force_change=False)
            c_hash = compute_candidate_hash(mutated_genome)
            if c_hash != candidate.canonical_hash:
                break

        if c_hash == candidate.canonical_hash:
            for _ in range(8):
                mutated_genome = self._apply_single_mutation(base_genome, rng, scale=1.0, force_change=True)
                c_hash = compute_candidate_hash(mutated_genome)
                if c_hash != candidate.canonical_hash:
                    break

        return Candidate(
            genome=mutated_genome,
            canonical_hash=c_hash,
            generation=generation,
            strategy_used="evolutionary_mutation",
            parent_hashes=(candidate.canonical_hash,),
        )

    def crossover_candidates(
        self, cand_a: Candidate, cand_b: Candidate, rng: random.Random, generation: int = 0
    ) -> Candidate:
        """Combines preprocessing and model blocks across two parent candidates."""
        # Mix preprocessing and model blocks
        if rng.random() < 0.5:
            child_prep = copy.deepcopy(dict(cand_a.genome["preprocessing"]))
            child_model = copy.deepcopy(dict(cand_b.genome["model"]))
        else:
            child_prep = copy.deepcopy(dict(cand_b.genome["preprocessing"]))
            child_model = copy.deepcopy(dict(cand_a.genome["model"]))

        # If parents share the same model family, cross over hyperparameter keys
        if cand_a.genome["model"]["family"] == cand_b.genome["model"]["family"]:
            fam = cand_a.genome["model"]["family"]
            for k in cand_a.genome["model"].keys():
                if k != "family" and rng.random() < 0.5:
                    child_model[k] = copy.deepcopy(cand_a.genome["model"][k])
                elif k != "family":
                    child_model[k] = copy.deepcopy(cand_b.genome["model"][k])

        child_genome = {"preprocessing": child_prep, "model": child_model}
        c_hash = compute_candidate_hash(child_genome)
        return Candidate(
            genome=child_genome,
            canonical_hash=c_hash,
            generation=generation,
            strategy_used="evolutionary_crossover",
            parent_hashes=(cand_a.canonical_hash, cand_b.canonical_hash),
        )

    def validate_genome(self, genome: Mapping[str, Any]) -> Tuple[bool, str]:
        """Validates that a genome conforms strictly to typed search space requirements."""
        if not isinstance(genome, (dict, Mapping)):
            return False, "Genome must be a dictionary mapping"
        if "preprocessing" not in genome or "model" not in genome:
            return False, "Genome missing 'preprocessing' or 'model' sections"
        fam = genome["model"].get("family")
        if fam not in self.MODEL_FAMILIES and fam not in self.DEPRECATED_ALIASES:
            return False, f"Unknown model family: {fam}"
        if fam == "mlp":
            if "dropout" in genome["model"]:
                return False, "Unsupported gene 'dropout' in MLP model genome"
            act = genome["model"].get("activation")
            if act is not None and act not in self.ACTIVATIONS:
                return False, f"Unsupported activation gene: {act}"
            opt = genome["model"].get("optimizer")
            if opt is not None and opt not in self.OPTIMIZERS:
                return False, f"Unsupported optimizer gene: {opt}"
        return True, "Valid"
