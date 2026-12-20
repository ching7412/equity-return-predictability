"""M4: nested walk-forward model benchmark (protocol sections 6-10).

Usage:
  python -m src.models.run                       # all baselines and models
  python -m src.models.run --models ridge lasso  # a subset (finished models are reused)

Efficiency (same result as the protocol's procedure): with a fixed search seed the
candidate list is identical for every outer fold, and the training set for
"validate / test on year v" is the same in every fold (2015..v-1, purged against v).
So each candidate is fitted once per year v in 2018..2025 and predicts all of year v.
Inner scores use only inner-validation rows (with truncation); the outer prediction
for test year Y is the prediction of the candidate selected from inner scores alone.

Outputs: experiments/<run_name>/ (predictions.parquet is git-ignored)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.evaluation.metrics import daily_mse, diebold_mariano, evaluate
from src.models.candidates import make_estimator, sample_candidates
from src.validation.splits import folds_from_config

ROOT = Path(__file__).resolve().parents[2]
BASELINES = ["zero_predictor", "global_historical_mean", "stock_specific_historical_mean"]


def log(msg: str) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


class Data:
    """Panel rows with all features present; the same rows are used for every model."""

    def __init__(self, panel: pd.DataFrame, features: list[str], target: str, mcfg: dict):
        complete = panel[features].notna().all(axis=1)
        self.dropped = int((~complete).sum())
        self.panel = panel[complete].reset_index(drop=True)
        self.X = self.panel[features].to_numpy(np.float64)
        self.y = self.panel[target].to_numpy(np.float64)
        self.date = self.panel["date"]
        self.year = self.date.dt.year.to_numpy()
        self.folds = folds_from_config(self.panel, mcfg)
        self.train_dates = self._train_dates_by_year()

    def _train_dates_by_year(self) -> dict[int, pd.DatetimeIndex]:
        """Training dates for 'validate / test on year v'; identical across folds (asserted)."""
        out: dict[int, pd.DatetimeIndex] = {}
        for f in self.folds:
            for s in [*f.inner, f.outer]:
                v = s.test_dates.min().year
                if v in out and not out[v].equals(s.train_dates):
                    raise AssertionError(f"training dates for year {v} differ across folds")
                out[v] = s.train_dates
        return out

    def rows(self, dates: pd.DatetimeIndex) -> np.ndarray:
        return np.flatnonzero(self.date.isin(dates).to_numpy())

    def year_rows(self, v: int) -> np.ndarray:
        return np.flatnonzero(self.year == v)


def inner_scores(data: Data, preds: dict[int, np.ndarray]) -> dict[int, tuple[float, dict]]:
    """For each outer test year: mean over inner folds of the daily cross-sectional MSE.

    Uses only inner-validation rows; outer-test predictions are never read here.
    """
    out = {}
    for f in data.folds:
        fold_mse = {}
        for s in f.inner:
            v = s.test_dates.min().year
            year_idx = data.year_rows(v)
            keep = data.date.iloc[year_idx].isin(s.test_dates).to_numpy()   # truncation
            idx = year_idx[keep]
            fold_mse[v] = daily_mse(data.date.iloc[idx], data.y[idx], preds[v][keep])
        out[f.test_year] = (float(np.mean(list(fold_mse.values()))), fold_mse)
    return out


def run_tuned(model: str, mcfg: dict, data: Data, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    candidates = sample_candidates(model, mcfg, seed)
    years = sorted(data.train_dates) if mcfg.get("hyperparameter_tuning") else [f.test_year for f in data.folds]
    score_rows, all_preds = [], []
    for ci, params in enumerate(candidates):
        t0, preds = time.time(), {}
        for v in years:
            tr = data.rows(data.train_dates[v])
            est = make_estimator(model, mcfg, params, len(tr), seed)
            est.fit(data.X[tr], data.y[tr])
            preds[v] = est.predict(data.X[data.year_rows(v)])
        all_preds.append(preds)
        if mcfg.get("hyperparameter_tuning"):
            for Y, (score, per_fold) in inner_scores(data, preds).items():
                score_rows.append({"model": model, "candidate": ci, "params": json.dumps(params),
                                   "outer_test_year": Y, "inner_mean_mse": score,
                                   **{f"inner_mse_{v}": m for v, m in per_fold.items()}})
        log(f"  {model} candidate {ci + 1}/{len(candidates)} {params} ({time.time() - t0:.1f}s)")

    scores = pd.DataFrame(score_rows)
    selected, outer = [], {}
    for f in data.folds:
        Y = f.test_year
        if len(candidates) == 1:
            best = 0
        else:
            s = scores[scores["outer_test_year"] == Y]
            best = int(s.loc[s["inner_mean_mse"].idxmin(), "candidate"])   # ties -> first
        selected.append({"model": model, "outer_test_year": Y, "candidate": best,
                         "params": json.dumps(candidates[best])})
        outer[Y] = all_preds[best][Y]
    return scores, pd.DataFrame(selected), outer


def run_baseline(name: str, data: Data) -> dict:
    outer = {}
    for f in data.folds:
        tr, te = data.rows(f.outer.train_dates), data.year_rows(f.test_year)
        if name == "zero_predictor":
            pred = np.zeros(len(te))
        else:
            global_mean = data.y[tr].mean()
            if name == "global_historical_mean":
                pred = np.full(len(te), global_mean)
            else:
                means = pd.Series(data.y[tr]).groupby(data.panel["ticker"].iloc[tr].to_numpy()).mean()
                pred = data.panel["ticker"].iloc[te].map(means).fillna(global_mean).to_numpy()
        outer[f.test_year] = pred
    return outer


def to_frame(data: Data, model: str, outer: dict[int, np.ndarray]) -> pd.DataFrame:
    parts = []
    for Y, pred in outer.items():
        idx = data.year_rows(Y)
        parts.append(pd.DataFrame({"date": data.date.iloc[idx].to_numpy(),
                                   "ticker": data.panel["ticker"].iloc[idx].to_numpy(),
                                   "model": model, "y": data.y[idx], "yhat": pred}))
    return pd.concat(parts, ignore_index=True)


def summarize(preds: pd.DataFrame, horizon: int, dm_lags: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for (model, year), g in preds.groupby(["model", preds["date"].dt.year]):
        rows.append({"model": model, "year": year, **evaluate(g["date"], g["y"], g["yhat"])})
    for model, g in preds.groupby("model"):
        rows.append({"model": model, "year": "pooled", **evaluate(g["date"], g["y"], g["yhat"])})
    metrics = pd.DataFrame(rows)

    loss = preds.assign(se=(preds["y"] - preds["yhat"]) ** 2).pivot_table(
        index="date", columns="model", values="se", aggfunc="mean")
    dm = []
    for model in loss.columns:
        if model == "zero_predictor":
            continue
        for lags in dm_lags:
            dm.append({"model": model, "benchmark": "zero_predictor", "nw_lags": lags,
                       **diebold_mariano(loss[model].to_numpy(), loss["zero_predictor"].to_numpy(), lags, horizon)})
    return metrics, pd.DataFrame(dm)


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="v1_main")
    ap.add_argument("--models", nargs="*", help="subset of baselines/models (default: all enabled)")
    args = ap.parse_args()

    mcfg = yaml.safe_load(open(ROOT / "configs" / "model_config.yaml"))
    fcfg = yaml.safe_load(open(ROOT / "configs" / "feature_config.yaml"))
    seed = mcfg["hyperparameter_tuning"]["search_seed"]
    panel = pd.read_parquet(ROOT / "data" / "processed" / "panel.parquet")
    data = Data(panel, list(fcfg["features"]), fcfg["target"]["name"], mcfg)
    log(f"rows {len(data.y):,} (dropped {data.dropped} with missing features), "
        f"{len(data.folds)} outer folds, training years {sorted(data.train_dates)}")

    out_dir = ROOT / "experiments" / args.run_name
    model_dir = out_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    names = [b for b in BASELINES if mcfg["baselines"][b]["enabled"]] + \
            [m for m, c in mcfg["models"].items() if c.get("enabled")]
    todo = args.models or names

    timings = {}
    for name in todo:
        path = model_dir / f"{name}_predictions.parquet"
        if path.exists():
            log(f"{name}: already done, reusing {path.name}")
            continue
        t0 = time.time()
        log(f"{name}: start")
        if name in BASELINES:
            outer = run_baseline(name, data)
        else:
            scores, selected, outer = run_tuned(name, mcfg["models"][name], data, seed)
            scores.to_csv(model_dir / f"{name}_candidate_scores.csv", index=False)
            selected.to_csv(model_dir / f"{name}_selected.csv", index=False)
        to_frame(data, name, outer).to_parquet(path, index=False)
        timings[name] = round(time.time() - t0, 1)
        log(f"{name}: done in {timings[name]}s")

    done = [n for n in names if (model_dir / f"{n}_predictions.parquet").exists()]
    preds = pd.concat([pd.read_parquet(model_dir / f"{n}_predictions.parquet") for n in done], ignore_index=True)
    preds.to_parquet(out_dir / "predictions.parquet", index=False)
    ev = mcfg["evaluation"]["statistical_comparison"]
    lags = sorted({ev["minimum_hac_lags_for_five_day_overlapping_target"], 10})
    metrics, dm = summarize(preds, mcfg["project"]["prediction_horizon_trading_days"], lags)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    dm.to_csv(out_dir / "dm_tests.csv", index=False)
    selected = [pd.read_csv(p) for p in sorted(model_dir.glob("*_selected.csv"))]
    if selected:
        pd.concat(selected).to_csv(out_dir / "selected_params.csv", index=False)

    manifest_path = out_dir / "manifest.yaml"
    manifest = yaml.safe_load(open(manifest_path)) if manifest_path.exists() else {}
    manifest.update({
        "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(), "seed": seed, "models_done": done,
        "rows": len(data.y), "rows_dropped_missing_features": data.dropped,
        "panel_manifest": yaml.safe_load(open(ROOT / "data" / "processed" / "panel_manifest.yaml")),
        "versions": {m: __import__(m).__version__ for m in ["sklearn", "xgboost", "lightgbm", "pandas", "numpy"]},
    })
    manifest.setdefault("timings_seconds", {}).update(timings)
    with open(manifest_path, "w") as f:
        yaml.safe_dump(manifest, f, sort_keys=False)

    pooled = metrics[metrics["year"] == "pooled"].set_index("model")
    cols = ["mse", "r2_oos", "mean_rank_ic", "rank_ic_ir"]
    log("pooled outer-test results:\n" + pooled.loc[done, cols].to_string(float_format=lambda x: f"{x:.6f}"))


if __name__ == "__main__":
    main()
