"""Prediction metrics (protocol section 10). All functions take aligned 1-D arrays/Series."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def daily_mse(date: pd.Series, y: np.ndarray, yhat: np.ndarray) -> float:
    """Mean over dates of the cross-sectional MSE: the model-selection criterion (protocol 8.3)."""
    return float(pd.Series((np.asarray(y) - np.asarray(yhat)) ** 2).groupby(np.asarray(date)).mean().mean())


def daily_rank_ic(date: pd.Series, y: np.ndarray, yhat: np.ndarray) -> pd.Series:
    """Spearman correlation across stocks within each date. NaN when predictions are constant."""
    df = pd.DataFrame({"date": np.asarray(date), "y": np.asarray(y), "p": np.asarray(yhat)})
    g = df.groupby("date")
    df["ry"], df["rp"] = g["y"].rank(), g["p"].rank()
    def corr(d):
        if d["rp"].nunique() < 2 or d["ry"].nunique() < 2:
            return np.nan
        return np.corrcoef(d["ry"], d["rp"])[0, 1]
    return df.groupby("date")[["ry", "rp"]].apply(corr)


def evaluate(date: pd.Series, y: np.ndarray, yhat: np.ndarray) -> dict:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    err = y - yhat
    ic = daily_rank_ic(date, y, yhat)
    mse = float(np.mean(err ** 2))
    return {
        "n_obs": len(y), "n_dates": int(pd.Series(np.asarray(date)).nunique()),
        "mse": mse, "rmse": float(np.sqrt(mse)), "mae": float(np.mean(np.abs(err))),
        "daily_mse": daily_mse(date, y, yhat),
        "r2_oos": float(1 - np.sum(err ** 2) / np.sum(y ** 2)),        # vs zero predictor (protocol 10.2)
        "mean_rank_ic": float(ic.mean()), "rank_ic_std": float(ic.std()),
        "rank_ic_ir": float(ic.mean() / ic.std()) if ic.std() > 0 else np.nan,   # not annualized
    }


def newey_west_var(x: np.ndarray, lags: int) -> float:
    """HAC long-run variance with Bartlett weights."""
    x = np.asarray(x, float) - np.mean(x)
    T = len(x)
    v = x @ x / T
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (x[k:] @ x[:-k]) / T
    return float(v)


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, lags: int, horizon: int) -> dict:
    """Modified DM test (Harvey-Leybourne-Newbold) on daily loss series; d = loss_a - loss_b.

    Negative statistic means model A has lower loss than model B.
    """
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    T = len(d)
    var = newey_west_var(d, lags)
    if var <= 0:
        return {"dm_stat": np.nan, "p_value": np.nan, "mean_loss_diff": float(d.mean()), "T": T}
    dm = d.mean() / np.sqrt(var / T)
    h = horizon
    dm *= np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    p = 2 * stats.t.sf(abs(dm), df=T - 1)
    return {"dm_stat": float(dm), "p_value": float(p), "mean_loss_diff": float(d.mean()), "T": T}
