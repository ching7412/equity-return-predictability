"""M4 tests: candidate sampling, metrics, and that model selection never reads outer-test data."""
import numpy as np
import pandas as pd
import pytest
import yaml
from pathlib import Path

from src.evaluation.metrics import daily_mse, daily_rank_ic, diebold_mariano, evaluate, newey_west_var
from src.models.candidates import sample_candidates, valid
from src.models.run import Data, inner_scores, run_baseline

ROOT = Path(__file__).resolve().parents[1]
MCFG = yaml.safe_load(open(ROOT / "configs" / "model_config.yaml"))


# ---------- candidates ----------
@pytest.mark.parametrize("model", ["ridge", "lasso", "elastic_net", "random_forest", "xgboost", "lightgbm"])
def test_candidates_follow_config(model):
    cfg = MCFG["models"][model]
    a, b = sample_candidates(model, cfg, 42), sample_candidates(model, cfg, 42)
    assert a == b                                            # same seed -> same list in every fold
    assert len(a) == cfg["search"]["n_iter"]
    space = cfg["search"]["parameters"]
    for c in a:
        assert set(c) == set(space)
        for p, v in c.items():
            if space[p]["distribution"] == "categorical":
                assert v in space[p]["values"]
            else:
                assert space[p]["low"] <= v <= space[p]["high"]
    if all(s["distribution"] == "categorical" for s in space.values()):
        assert len({tuple(sorted(c.items())) for c in a}) == len(a)   # no duplicates


def test_lightgbm_rejects_impossible_leaf_counts():
    assert not valid("lightgbm", {"num_leaves": 15, "max_depth": 3})
    assert valid("lightgbm", {"num_leaves": 7, "max_depth": 3})
    assert all(valid("lightgbm", c) for c in sample_candidates("lightgbm", MCFG["models"]["lightgbm"], 42))


def test_untuned_model_has_one_candidate():
    assert sample_candidates("ols", MCFG["models"]["ols"], 42) == [{}]


# ---------- metrics ----------
def test_daily_mse_weights_each_date_equally():
    date = pd.Series(["d1", "d1", "d1", "d2"])
    y, p = np.array([1.0, 1.0, 1.0, 3.0]), np.zeros(4)
    assert daily_mse(date, y, p) == pytest.approx((1.0 + 9.0) / 2)     # pooled MSE would be 3.0


def test_rank_ic_and_r2():
    date = pd.Series(["d1"] * 4 + ["d2"] * 4)
    y = np.array([1, 2, 3, 4, 4, 3, 2, 1.0])
    ic = daily_rank_ic(date, y, y)
    assert ic.tolist() == pytest.approx([1.0, 1.0])
    assert daily_rank_ic(date, y, np.zeros(8)).isna().all()          # constant prediction -> undefined
    m = evaluate(date, y, np.zeros(8))
    assert m["r2_oos"] == pytest.approx(0.0)


def test_newey_west_reduces_to_variance_without_lags():
    x = np.random.default_rng(0).normal(size=500)
    assert newey_west_var(x, 0) == pytest.approx(np.var(x))


def test_dm_detects_better_model():
    rng = np.random.default_rng(1)
    base = rng.normal(1, 0.1, 400) ** 2
    res = diebold_mariano(base * 0.8, base, lags=4, horizon=5)
    assert res["dm_stat"] < -3 and res["p_value"] < 0.01


# ---------- selection isolation ----------
def tiny_data():
    cal = pd.bdate_range("2015-01-01", "2026-01-15")
    label_end = pd.Series(cal, index=cal).shift(-5)
    obs = cal[cal <= "2025-12-31"]
    rng = np.random.default_rng(0)
    panel = pd.DataFrame([(d, t, label_end[d]) for d in obs for t in ["A", "B"]],
                         columns=["date", "ticker", "label_end_date"])
    panel["f1"] = rng.normal(size=len(panel))
    panel["y"] = rng.normal(size=len(panel))
    return Data(panel, ["f1"], "y", MCFG)


def test_inner_scores_ignore_outer_test_predictions():
    data = tiny_data()
    preds = {v: np.zeros(len(data.year_rows(v))) for v in sorted(data.train_dates)}
    before = inner_scores(data, preds)
    for f in data.folds:
        Y = f.test_year
        after = inner_scores(data, {**preds, Y: np.full_like(preds[Y], 1e6)})
        assert after[Y] == before[Y]     # fold Y's selection is unaffected by year-Y predictions


def test_inner_scores_respect_truncation():
    data = tiny_data()
    preds = {v: np.zeros(len(data.year_rows(v))) for v in sorted(data.train_dates)}
    base = inner_scores(data, preds)
    # Poison the last 5 trading days of 2019: they are truncated for the 2020 fold only.
    idx = data.year_rows(2019)
    last5 = data.date.iloc[idx].isin(sorted(data.date.iloc[idx].unique())[-5:]).to_numpy()
    p2019 = preds[2019].copy()
    p2019[last5] = 1e6
    after = inner_scores(data, {**preds, 2019: p2019})
    assert after[2020] == base[2020]
    assert after[2021][0] > base[2021][0]


def test_training_dates_shared_across_folds():
    data = tiny_data()
    for v, dates in data.train_dates.items():
        assert dates.max() < pd.Timestamp(f"{v}-01-01")


def test_baselines_use_training_labels_only():
    data = tiny_data()
    clean = run_baseline("stock_specific_historical_mean", data)
    data.y = data.y.copy()
    data.y[data.year >= 2020] += 100                                  # change only test-period labels
    after = run_baseline("stock_specific_historical_mean", data)
    assert np.allclose(clean[2020], after[2020])
