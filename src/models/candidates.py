"""Hyperparameter candidates and estimators built from configs/model_config.yaml."""
from __future__ import annotations

import itertools
import math

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ESTIMATORS = {
    "sklearn.linear_model.LinearRegression": ("sklearn.linear_model", "LinearRegression"),
    "sklearn.linear_model.Ridge": ("sklearn.linear_model", "Ridge"),
    "sklearn.linear_model.Lasso": ("sklearn.linear_model", "Lasso"),
    "sklearn.linear_model.ElasticNet": ("sklearn.linear_model", "ElasticNet"),
    "sklearn.ensemble.RandomForestRegressor": ("sklearn.ensemble", "RandomForestRegressor"),
    "xgboost.XGBRegressor": ("xgboost", "XGBRegressor"),
    "xgboost.XGBRFRegressor": ("xgboost", "XGBRFRegressor"),
    "lightgbm.LGBMRegressor": ("lightgbm", "LGBMRegressor"),
}


def valid(model: str, params: dict) -> bool:
    """LightGBM: a depth-limited binary tree has at most 2**max_depth leaves."""
    if model == "lightgbm" and "num_leaves" in params and params.get("max_depth", -1) > 0:
        return params["num_leaves"] <= 2 ** params["max_depth"]
    return True


def sample_candidates(model: str, mcfg: dict, seed: int) -> list[dict]:
    """Randomized search candidates. The same seed gives the same list for every outer fold.

    All-categorical spaces are sampled without replacement from the valid grid;
    spaces with a continuous dimension are sampled independently per draw.
    """
    if not mcfg.get("hyperparameter_tuning"):
        return [{}]
    search = mcfg["search"]
    space, n_iter = search["parameters"], search["n_iter"]
    rng = np.random.default_rng(seed)
    names = list(space)
    if all(space[p]["distribution"] == "categorical" for p in names):
        grid = [dict(zip(names, combo)) for combo in itertools.product(*(space[p]["values"] for p in names))]
        grid = [g for g in grid if valid(model, g)]
        picks = rng.choice(len(grid), size=min(n_iter, len(grid)), replace=False)
        return [_native(grid[i]) for i in picks]
    out = []
    while len(out) < n_iter:
        cand = {}
        for p in names:
            spec = space[p]
            if spec["distribution"] == "loguniform":
                cand[p] = float(math.exp(rng.uniform(math.log(spec["low"]), math.log(spec["high"]))))
            elif spec["distribution"] == "categorical":
                cand[p] = spec["values"][rng.integers(len(spec["values"]))]
            else:
                raise ValueError(f"{model}.{p}: unknown distribution {spec['distribution']}")
        if valid(model, cand):
            out.append(_native(cand))
    return out


def _native(d: dict) -> dict:
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in d.items()}


def make_estimator(model: str, mcfg: dict, params: dict, n_train: int, seed: int):
    """Unfitted estimator (with StandardScaler for linear models)."""
    module, cls = ESTIMATORS[mcfg["estimator"]]
    Est = getattr(__import__(module, fromlist=[cls]), cls)
    kw = dict(mcfg.get("fixed_parameters", {}))
    kw.update(params)
    if model == "ridge" and mcfg.get("alpha_scale") == "per_sample":
        kw["alpha"] = kw["alpha"] * n_train        # sklearn Ridge penalizes the summed loss
    if model in ("lasso", "elastic_net"):
        kw.setdefault("max_iter", 5000)
        kw.setdefault("random_state", seed)
    if model == "random_forest":
        kw.setdefault("random_state", seed)
    est = Est(**kw)
    if mcfg.get("preprocessing", {}).get("standardize_features"):
        return make_pipeline(StandardScaler(), est)
    return est
