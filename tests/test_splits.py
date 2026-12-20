"""M3 tests: nested walk-forward splits follow protocol section 6."""
import numpy as np
import pandas as pd
import pytest

from src.validation.splits import date_table, make_folds

HORIZON = 5
OUTER = [2020, 2021, 2022, 2023, 2024, 2025]


def synthetic_panel(tickers=("AAA", "BBB", "CCC")):
    cal = pd.bdate_range("2015-01-01", "2026-01-15")
    cal = cal.drop(pd.DatetimeIndex(["2019-12-25", "2020-01-01"]))       # holidays at the 2020 boundary
    label_end = pd.Series(cal, index=cal).shift(-HORIZON)
    obs = cal[(cal <= "2025-12-31")]
    return pd.DataFrame([(d, t, label_end[d]) for d in obs for t in tickers],
                        columns=["date", "ticker", "label_end_date"])


@pytest.fixture(scope="module")
def setup():
    panel = synthetic_panel()
    return panel, make_folds(panel, OUTER, 2015, 2018)


def all_splits(folds):
    for f in folds:
        yield from f.inner
        yield f.outer


def test_fold_structure(setup):
    _, folds = setup
    assert [f.test_year for f in folds] == OUTER
    assert [[s.name.split("_")[-1] for s in f.inner] for f in folds][0] == ["2018", "2019"]
    assert [len(f.inner) for f in folds] == [2, 3, 4, 5, 6, 7]       # 27 inner fits per candidate
    for s in all_splits(folds):
        assert s.train_dates.min() == pd.Timestamp("2015-01-01")    # expanding from 2015


def test_purge_rule_every_boundary(setup):
    """max(train.label_end_date) < min(next period observation date)."""
    panel, folds = setup
    labels = date_table(panel)
    for s in all_splits(folds):
        assert labels[s.train_dates].max() < s.test_dates.min(), s.name
        assert s.train_dates.max() < s.test_dates.min()
        assert not set(s.train_dates) & set(s.test_dates)


def test_purge_removes_exactly_the_overlapping_dates(setup):
    """With a 5-day label, exactly the last 5 trading dates before the boundary are purged."""
    panel, folds = setup
    cal = date_table(panel).index
    outer_2020 = folds[0].outer
    boundary = cal.get_loc(pd.Timestamp("2020-01-02"))
    assert list(outer_2020.purged_dates) == list(cal[boundary - HORIZON:boundary])
    assert len(outer_2020.purged_dates) == HORIZON                   # holidays don't change the count


def test_inner_validation_truncated_before_outer_test(setup):
    panel, folds = setup
    labels = date_table(panel)
    for f in folds:
        outer_start = f.outer.test_dates.min()
        for s in f.inner:
            assert labels[s.test_dates].max() < outer_start, s.name
        last_inner = f.inner[-1]                                     # year just before the outer test
        assert len(last_inner.truncated_dates) == HORIZON
        assert all(len(s.truncated_dates) == 0 for s in f.inner[:-1])


def test_outer_test_is_the_full_year(setup):
    panel, folds = setup
    for f in folds:
        year_dates = panel.loc[panel["date"].dt.year == f.test_year, "date"].unique()
        assert len(f.outer.test_dates) == len(year_dates)
        assert len(f.outer.truncated_dates) == 0


def test_rows_keep_all_stocks_of_a_date_together(setup):
    panel, folds = setup
    tr, te = folds[2].outer.rows(panel)
    assert len(tr) % 3 == 0 and len(te) % 3 == 0
    assert panel.iloc[tr]["date"].max() < panel.iloc[te]["date"].min()
    assert panel.iloc[te].groupby("date").size().eq(3).all()


def test_inconsistent_label_end_across_stocks_is_rejected():
    panel = synthetic_panel()
    panel.loc[1, "label_end_date"] += pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="differs across stocks"):
        make_folds(panel, OUTER, 2015, 2018)
