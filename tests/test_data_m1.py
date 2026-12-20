import numpy as np
import pandas as pd
import pytest

from src.data.download import parse_fred_csv, to_long
from src.data.validate import check_fred, check_prices

CFG = {"max_abs_daily_return": 0.5, "min_coverage": 0.98}


def make_prices(tickers=("AAA", "SPY"), n=30):
    dates = pd.bdate_range("2015-01-01", periods=n)
    rows = []
    for t in tickers:
        close = np.linspace(100, 110, n)
        rows.append(pd.DataFrame({"date": dates, "ticker": t, "open": close, "high": close * 1.01,
                                  "low": close * 0.99, "close": close, "adj_close": close * 0.98,
                                  "volume": 1e6, "dividends": 0.0, "stock_splits": 0.0}))
    return pd.concat(rows, ignore_index=True)


def run(prices, expected=("AAA", "SPY")):
    dates = prices["date"]
    return check_prices(prices, list(expected), "SPY", CFG, str(dates.min().date()), str(dates.max().date()))


def test_to_long_reshapes_and_drops_empty_tickers():
    dates = pd.date_range("2015-01-02", periods=3)
    cols = pd.MultiIndex.from_product([["AAA", "BBB"], ["Open", "High", "Low", "Close", "Adj Close",
                                                        "Volume", "Dividends", "Stock Splits"]])
    raw = pd.DataFrame(1.0, index=dates, columns=cols)
    raw["BBB"] = np.nan  # failed download
    out = to_long(raw, ["AAA", "BBB", "CCC"])
    assert set(out["ticker"]) == {"AAA"} and len(out) == 3
    assert list(out.columns[:4]) == ["date", "ticker", "open", "high"]


def test_parse_fred_csv_treats_dot_as_missing():
    df = parse_fred_csv("observation_date,VIXCLS\n2015-01-02,17.79\n2015-01-05,.\n", "VIXCLS")
    assert df["value"].isna().tolist() == [False, True]
    assert (df["series_id"] == "VIXCLS").all()


def test_clean_data_passes():
    report, summary = run(make_prices())
    assert report["errors"] == [] and report["warnings"] == []
    assert summary["coverage"].eq(1.0).all()


def test_missing_ticker_duplicates_and_nonpositive_are_errors():
    p = make_prices()
    p = pd.concat([p, p.iloc[[0]]], ignore_index=True)       # duplicate row
    p.loc[5, "close"] = -1.0                                  # non-positive price
    report, _ = run(p, expected=("AAA", "SPY", "ZZZ"))
    text = " ".join(report["errors"])
    assert "ZZZ" in text and "duplicate" in text and "non-positive" in text


def test_gap_abnormal_return_and_early_end_are_warnings():
    p = make_prices()
    aaa = lambda df: df.index[df["ticker"] == "AAA"]
    p = p.drop(aaa(p)[10:12])                                 # 2 missing days -> coverage < 98%
    p.loc[aaa(p)[15], "adj_close"] *= 3                       # +200% jump, then -67% back
    p = p.drop(aaa(p)[-3:])                                   # ends before research end
    report, summary = run(p)
    text = " ".join(report["warnings"])
    assert report["errors"] == []
    for label in ("coverage", "abnormal", "ends before"):
        assert label in text
    assert summary.set_index("ticker").loc["AAA", "abnormal_returns"] == 2


def test_adjustment_ratio_decrease_is_flagged():
    p = make_prices()
    later = p.index[(p["ticker"] == "AAA") & (p["date"] >= p["date"].iloc[20])]
    p.loc[later, "adj_close"] *= 0.95                         # adj/close ratio falls: wrong direction
    report, _ = run(p)
    assert any("ratio decreases" in w for w in report["warnings"])


def test_fred_checks():
    dates = pd.bdate_range("2015-01-01", "2015-03-31")
    fred = pd.DataFrame({"date": dates, "series_id": "VIXCLS", "value": 15.0})
    fred = fred.drop(fred.index[10:20])                       # 10-business-day gap
    report = check_fred(fred, ["VIXCLS", "DGS10"], "2015-03-31")
    assert any("DGS10" in e for e in report["errors"])
    assert any("gap" in w for w in report["warnings"])
    assert check_fred(fred, ["VIXCLS"], "2015-12-31")["errors"]  # ends too early
