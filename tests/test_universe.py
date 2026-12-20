import numpy as np
import pandas as pd
import pytest

from src.data.universe import allocate_sectors, build_universe, compute_stats, select_within_sector


def test_allocation_sums_respects_floor_and_cap():
    counts = pd.Series({"Tech": 60, "Fin": 50, "Util": 5, "RE": 3})
    alloc = allocate_sectors(counts, 40, min_per_sector=4)
    assert alloc.sum() == 40
    assert alloc["RE"] == 3          # capped by availability
    assert alloc["Util"] >= 4
    assert (alloc <= counts[alloc.index]).all()


def test_allocation_raises_when_not_enough():
    with pytest.raises(ValueError):
        allocate_sectors(pd.Series({"A": 3}), 10, 1)


def test_selection_leaders_and_determinism():
    df = pd.DataFrame({"ticker": list("ABCDEFGHIJ"), "avg_dollar_volume": range(10, 0, -1)})
    a = select_within_sector(df, 4, 0.7, np.random.default_rng(42))
    b = select_within_sector(df, 4, 0.7, np.random.default_rng(42))
    assert list(a["ticker"]) == list(b["ticker"])
    assert list(a["ticker"][:3]) == ["A", "B", "C"]   # ceil(4*0.7)=3 leaders
    assert set(a["ticker"][3:]) <= set("DEFGHIJ")


def test_stats_ignore_data_after_selection_date():
    idx = pd.bdate_range("2014-01-01", "2015-03-31")
    df = pd.DataFrame({"Close": 10.0, "Volume": 1_000_000.0}, index=idx)
    df.loc[df.index > "2014-12-31", "Volume"] = 1e12   # future spike must not leak
    st = compute_stats({"X": df}, "2014-12-31", 60)
    assert st.loc[0, "avg_dollar_volume"] == pytest.approx(10_000_000)
    assert st.loc[0, "history_days"] == (idx <= "2014-12-31").sum()


def test_build_universe_excludes_short_history_and_illiquid():
    cand = pd.DataFrame({"ticker": ["OK", "NEW", "THIN"], "sector": ["S"] * 3})
    stats = pd.DataFrame({"ticker": ["OK", "NEW", "THIN"], "history_days": [300, 100, 300],
                          "avg_dollar_volume": [5e7, 5e7, 1e6]})
    cfg = {"selection": {"min_history_days": 252, "min_dollar_volume": 2e7, "n_stocks": 1,
                         "min_per_sector": 1, "leader_fraction": 0.7, "random_seed": 42,
                         "selection_date": "2014-12-31"}}
    pool, sel = build_universe(cfg, cand, stats)
    assert list(sel["ticker"]) == ["OK"]


def test_one_share_class_per_company():
    cand = pd.DataFrame({"ticker": ["GOOGL", "GOOG", "X"], "cik": [1, 1, 2], "sector": ["S"] * 3})
    stats = pd.DataFrame({"ticker": ["GOOGL", "GOOG", "X"], "history_days": [300] * 3,
                          "avg_dollar_volume": [9e7, 8e7, 5e7]})
    cfg = {"selection": {"min_history_days": 252, "min_dollar_volume": 2e7, "n_stocks": 2,
                         "min_per_sector": 1, "leader_fraction": 1.0, "random_seed": 42,
                         "selection_date": "2014-12-31"}}
    _, sel = build_universe(cfg, cand, stats)
    assert sorted(sel["ticker"]) == ["GOOGL", "X"]
