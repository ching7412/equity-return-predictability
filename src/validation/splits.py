"""M3: nested expanding-window walk-forward splits with purging (protocol section 6).

Usage:  python -m src.validation.splits      # prints the split table for the real panel

Rules (all comparisons use trading dates and the stored label_end_date):
  * Split unit is the observation date: all stocks on a date go to the same partition.
  * Outer fold for test year Y: train on years [train_start, Y-1], test on year Y.
  * Inner folds for test year Y: for each v in [inner_start, Y-1], train on [train_start, v-1],
    validate on year v.
  * Purge: a training date is kept only if its label_end_date < first date of the next period.
  * Inner-validation truncation: an inner-validation date is kept only if its
    label_end_date < first date of the outer test year (so tuning never sees outer-test prices).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Split:
    name: str
    train_dates: pd.DatetimeIndex
    test_dates: pd.DatetimeIndex
    purged_dates: pd.DatetimeIndex          # removed from train by the purge rule
    truncated_dates: pd.DatetimeIndex = field(default_factory=lambda: pd.DatetimeIndex([]))  # removed from test

    def rows(self, panel: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Row positions of train and test observations in `panel`."""
        d = panel["date"]
        return np.flatnonzero(d.isin(self.train_dates)), np.flatnonzero(d.isin(self.test_dates))


@dataclass
class OuterFold:
    test_year: int
    outer: Split
    inner: list[Split]


def date_table(panel: pd.DataFrame) -> pd.Series:
    """observation date -> label_end_date (one value per date; checked)."""
    t = panel[["date", "label_end_date"]].drop_duplicates()
    if t["date"].duplicated().any():
        raise ValueError("label_end_date differs across stocks on the same date")
    return t.set_index("date")["label_end_date"].sort_index()


def _split(name: str, labels: pd.Series, train_years: tuple[int, int], test_year: int,
           test_label_limit: pd.Timestamp | None = None) -> Split:
    years = labels.index.year
    train = labels[(years >= train_years[0]) & (years <= train_years[1])]
    test = labels[years == test_year]
    if train.empty or test.empty:
        raise ValueError(f"{name}: empty train or test period")
    keep = train < test.index.min()                      # purge overlapping labels
    truncated = pd.DatetimeIndex([])
    if test_label_limit is not None:
        ok = test < test_label_limit
        truncated, test = test.index[~ok], test[ok]
    return Split(name, train.index[keep], test.index, train.index[~keep], truncated)


def make_folds(panel: pd.DataFrame, outer_test_years: list[int], train_start_year: int,
               inner_start_year: int) -> list[OuterFold]:
    labels = date_table(panel)
    folds = []
    for y in outer_test_years:
        outer = _split(f"outer_{y}", labels, (train_start_year, y - 1), y)
        outer_start = outer.test_dates.min()
        inner = [_split(f"outer_{y}/inner_{v}", labels, (train_start_year, v - 1), v, test_label_limit=outer_start)
                 for v in range(inner_start_year, y)]
        folds.append(OuterFold(y, outer, inner))
    return folds


def folds_from_config(panel: pd.DataFrame, model_config: dict) -> list[OuterFold]:
    v = model_config["validation"]
    return make_folds(panel, v["outer_test_years"], v["outer_training_start_year"], v["inner_validation_start_year"])


def summary(folds: list[OuterFold]) -> pd.DataFrame:
    rows = []
    for f in folds:
        for s in [*f.inner, f.outer]:
            rows.append({"split": s.name, "train": f"{s.train_dates.min().date()} → {s.train_dates.max().date()}",
                         "test": f"{s.test_dates.min().date()} → {s.test_dates.max().date()}",
                         "train_dates": len(s.train_dates), "test_dates": len(s.test_dates),
                         "purged": len(s.purged_dates), "truncated": len(s.truncated_dates)})
    return pd.DataFrame(rows)


def main() -> None:
    panel = pd.read_parquet(ROOT / "data" / "processed" / "panel.parquet", columns=["date", "label_end_date"])
    folds = folds_from_config(panel, yaml.safe_load(open(ROOT / "configs" / "model_config.yaml")))
    table = summary(folds)
    print(table.to_string(index=False))
    print(f"\n{len(folds)} outer folds, {sum(len(f.inner) for f in folds)} inner folds")


if __name__ == "__main__":
    main()
