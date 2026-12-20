"""M2 tests: feature formulas, target alignment, and no look-ahead."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.features.build import build_panel, fred_on_calendar, sector_relative

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(ROOT / "configs" / "feature_config.yaml"))
TICKERS = ["AAA", "BBB", "CCC", "DDD"]
SECTORS = pd.Series({"AAA": "Tech", "BBB": "Tech", "CCC": "Tech", "DDD": "Energy"})


def synthetic(n=120, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", periods=n)
    rows = []
    for t in TICKERS + ["SPY", "QQQ"]:
        p = 100 * np.cumprod(1 + rng.normal(0, 0.02, n))
        rows.append(pd.DataFrame({"date": dates, "ticker": t, "open": p, "high": p * 1.01, "low": p * 0.99,
                                  "close": p * 1.02, "adj_close": p, "volume": rng.integers(1e5, 1e6, n).astype(float),
                                  "dividends": 0.0, "stock_splits": 0.0}))
    prices = pd.concat(rows, ignore_index=True)
    fdates = pd.date_range(dates[0] - pd.Timedelta(days=10), dates[-1])  # FRED incl. weekends
    fred = pd.concat([pd.DataFrame({"date": fdates, "series_id": s, "value": rng.normal(v, 1, len(fdates))})
                      for s, v in [("VIXCLS", 20), ("DGS10", 3), ("DGS2", 2)]], ignore_index=True)
    return prices, fred


@pytest.fixture(scope="module")
def data():
    prices, fred = synthetic()
    return prices, fred, build_panel(prices, fred, SECTORS, CFG).set_index(["date", "ticker"])


def test_all_config_features_present(data):
    _, _, panel = data
    assert list(panel.columns[1:28]) == list(CFG["features"])
    assert {"excess_return_5d", "label_end_date", "sector"} <= set(panel.columns)


def test_no_look_ahead_truncation(data):
    """Features at dates <= cut must not change when all data after cut is removed."""
    prices, fred, full = data
    feats = list(CFG["features"])
    for cut in pd.bdate_range("2015-01-01", periods=120)[[30, 70, 100]]:
        short = build_panel(prices[prices["date"] <= cut], fred[fred["date"] <= cut], SECTORS, CFG)
        short = short.set_index(["date", "ticker"])[feats]
        pd.testing.assert_frame_equal(short, full.loc[short.index, feats])


def test_target_and_label_end_date(data):
    prices, _, panel = data
    P = prices.pivot(index="date", columns="ticker", values="adj_close")
    d = P.index[40]
    expected = (P["AAA"].iloc[45] / P["AAA"].iloc[40] - 1) - (P["SPY"].iloc[45] / P["SPY"].iloc[40] - 1)
    assert panel.loc[(d, "AAA"), "excess_return_5d"] == pytest.approx(expected)
    assert panel.loc[(d, "AAA"), "label_end_date"] == P.index[45]
    last = P.index[-5:]                          # no t+5 close yet
    assert panel.loc[last, "excess_return_5d"].isna().all()


def test_target_uses_future_only_through_label(data):
    """Changing a price after label_end_date must not change the target."""
    prices, fred, panel = data
    d = pd.bdate_range("2015-01-01", periods=120)[40]
    bumped = prices.copy()
    bumped.loc[bumped["date"] > d + pd.offsets.BDay(5), "adj_close"] *= 1.5
    again = build_panel(bumped, fred, SECTORS, CFG).set_index(["date", "ticker"])
    assert again.loc[(d, "AAA"), "excess_return_5d"] == pytest.approx(panel.loc[(d, "AAA"), "excess_return_5d"])


def test_formulas_spot_check(data):
    prices, _, panel = data
    P = prices.pivot(index="date", columns="ticker", values="adj_close")["AAA"]
    V = prices.pivot(index="date", columns="ticker", values="volume")["AAA"]
    C = prices.pivot(index="date", columns="ticker", values="close")["AAA"]
    i = 80
    d, r = P.index[i], P.pct_change()
    row = panel.loc[(d, "AAA")]
    assert row["ret_20d"] == pytest.approx(P.iloc[i] / P.iloc[i - 20] - 1)
    assert row["close_ma60_ratio"] == pytest.approx(P.iloc[i] / P.iloc[i - 59:i + 1].mean() - 1)
    assert row["vol_20d"] == pytest.approx(r.iloc[i - 19:i + 1].std())
    assert row["downside_vol_20d"] == pytest.approx(np.sqrt((r.iloc[i - 19:i + 1].clip(upper=0) ** 2).mean()))
    assert row["dollar_volume_ma20"] == pytest.approx(np.log((C * V).iloc[i - 19:i + 1].mean()))
    assert row["amihud_20d"] == pytest.approx(np.log((r.abs() / (C * V)).iloc[i - 19:i + 1].mean() * 1e6))
    assert np.isnan(panel.loc[(P.index[58], "AAA"), "ret_60d"])  # incomplete window -> missing
    assert not np.isnan(panel.loc[(P.index[60], "AAA"), "ret_60d"])


def test_market_features_identical_across_stocks(data):
    _, _, panel = data
    market = [n for n, f in CFG["features"].items() if f["family"] == "market_context"]
    assert (panel[market].groupby(level="date").nunique(dropna=False) <= 1).all().all()


def test_fred_lag_rules():
    cal = pd.DatetimeIndex(["2015-01-05", "2015-01-06"])
    fred = pd.DataFrame({"date": pd.to_datetime(["2015-01-02", "2015-01-05", "2015-01-06"]),
                         "series_id": "X", "value": [1.0, 2.0, 3.0]})
    assert fred_on_calendar(fred, "X", cal, lag=0).tolist() == [2.0, 3.0]   # same-day value
    assert fred_on_calendar(fred, "X", cal, lag=1).tolist() == [1.0, 2.0]   # strictly before t


def test_cross_sectional_rank_and_sector_leave_one_out():
    x = pd.DataFrame({"AAA": [0.1], "BBB": [0.3], "CCC": [0.5], "DDD": [0.2]})
    rel = sector_relative(x, SECTORS)
    assert rel["AAA"].iloc[0] == pytest.approx(0.1 - (0.3 + 0.5) / 2)
    assert np.isnan(rel["DDD"].iloc[0])                    # alone in its sector
    assert x.rank(axis=1, pct=True).iloc[0].tolist() == [0.25, 0.75, 1.0, 0.5]


def test_zero_volume_treated_as_missing():
    prices, fred = synthetic()
    d = prices["date"].unique()[80]
    prices.loc[(prices["ticker"] == "AAA") & (prices["date"] == d), "volume"] = 0
    panel = build_panel(prices, fred, SECTORS, CFG).set_index(["date", "ticker"])
    assert np.isnan(panel.loc[(d, "AAA"), "volume_change_1d"])
    assert np.isnan(panel.loc[(d, "AAA"), "dollar_volume_ma20"])
    assert not np.isnan(panel.loc[(d, "AAA"), "ret_1d"])   # price features unaffected
