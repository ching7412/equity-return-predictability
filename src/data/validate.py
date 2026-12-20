"""M1: data-quality checks on data/raw/.

Usage:  python -m src.data.validate [--config configs/data_config.yaml]

Errors (exit code 1) make the raw data unusable as-is; warnings are reported for review.
Outputs data/raw/validation_report.json and data/raw/ticker_summary.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PRICE_FIELDS = ["open", "high", "low", "close", "adj_close"]


def ticker_summary(prices: pd.DataFrame, calendar: pd.DatetimeIndex, max_abs_ret: float) -> pd.DataFrame:
    """One row per ticker: span, coverage of the benchmark calendar, and anomaly counts."""
    rows = []
    for t, df in prices.groupby("ticker"):
        df = df.sort_values("date")
        span = calendar[(calendar >= df["date"].min()) & (calendar <= df["date"].max())]
        ret = df["adj_close"].pct_change()
        ratio = df["adj_close"] / df["close"]  # rises on ex-dividend dates, never falls
        rows.append({
            "ticker": t,
            "first_date": df["date"].min().date(), "last_date": df["date"].max().date(),
            "rows": len(df),
            "coverage": len(set(span) & set(df["date"])) / max(len(span), 1),
            "off_calendar_days": int((~df["date"].isin(calendar)).sum()),
            "zero_volume_days": int((df["volume"] == 0).sum()),
            "abnormal_returns": int((ret.abs() > max_abs_ret).sum()),
            "max_abs_return": float(ret.abs().max()),
            "ohlc_inconsistent": int(((df["high"] < df[["open", "close", "low"]].max(axis=1) * (1 - 1e-6)) |
                                      (df["low"] > df[["open", "close", "high"]].min(axis=1) * (1 + 1e-6))).sum()),
            "adj_ratio_above_1": int((ratio > 1 + 1e-6).sum()),
            "adj_ratio_decreases": int((ratio.diff() < -1e-4).sum()),
            "dividend_days": int((df["dividends"] > 0).sum()),
            "split_days": int((df["stock_splits"] > 0).sum()),
        })
    return pd.DataFrame(rows)


def check_prices(prices: pd.DataFrame, expected: list[str], calendar_ticker: str, cfg: dict,
                 research_start: str, research_end: str) -> tuple[dict, pd.DataFrame]:
    errors, warnings = [], []

    missing = sorted(set(expected) - set(prices["ticker"]))
    if missing:
        errors.append(f"missing tickers: {missing}")
    dups = int(prices.duplicated(["ticker", "date"]).sum())
    if dups:
        errors.append(f"{dups} duplicate ticker-date rows")
    nan_rows = int(prices[["close", "adj_close", "volume"]].isna().any(axis=1).sum())
    if nan_rows:
        errors.append(f"{nan_rows} rows with missing close / adj_close / volume")
    nonpos = int((prices[PRICE_FIELDS] <= 0).any(axis=1).sum())
    if nonpos:
        errors.append(f"{nonpos} rows with non-positive prices")

    calendar = pd.DatetimeIndex(sorted(prices.loc[prices["ticker"] == calendar_ticker, "date"].unique()))
    if calendar.empty:
        errors.append(f"calendar ticker {calendar_ticker} has no data")
        return {"errors": errors, "warnings": warnings}, pd.DataFrame()

    summary = ticker_summary(prices, calendar, cfg["max_abs_daily_return"])
    start, end = pd.Timestamp(research_start).date(), pd.Timestamp(research_end).date()
    flags = {
        "coverage below threshold": summary["coverage"] < cfg["min_coverage"],
        f"starts after {start}": summary["first_date"] > start,
        f"ends before {end} (delisted / acquired / ticker change?)": summary["last_date"] < end,
        "abnormal daily returns": summary["abnormal_returns"] > 0,
        "zero-volume days": summary["zero_volume_days"] > 0,
        "OHLC inconsistent rows": summary["ohlc_inconsistent"] > 0,
        "adj_close / close ratio decreases (adjustment convention?)": summary["adj_ratio_decreases"] > 0,
        "adj_close above close": summary["adj_ratio_above_1"] > 0,
        "dates off the benchmark calendar": summary["off_calendar_days"] > 0,
    }
    for label, mask in flags.items():
        if mask.any():
            warnings.append(f"{label}: {sorted(summary.loc[mask, 'ticker'])}")
    return {"errors": errors, "warnings": warnings}, summary


def check_fred(fred: pd.DataFrame, series: list[str], research_end: str, max_gap_bdays: int = 5) -> dict:
    errors, warnings, info = [], [], {}
    for sid in series:
        g = fred[(fred["series_id"] == sid) & fred["value"].notna()].sort_values("date")
        if g.empty:
            errors.append(f"FRED {sid}: no observations")
            continue
        gaps = np.busday_count(g["date"].values[:-1].astype("datetime64[D]"),
                               g["date"].values[1:].astype("datetime64[D]"))
        info[sid] = {"obs": len(g), "first": str(g["date"].min().date()), "last": str(g["date"].max().date()),
                     "max_gap_business_days": int(gaps.max()) if len(gaps) else 0}
        if g["date"].max() < pd.Timestamp(research_end):
            errors.append(f"FRED {sid}: ends {info[sid]['last']}, before {research_end}")
        if info[sid]["max_gap_business_days"] > max_gap_bdays:
            warnings.append(f"FRED {sid}: gap of {info[sid]['max_gap_business_days']} business days")
    return {"errors": errors, "warnings": warnings, "series": info}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "data_config.yaml"))
    cfg = yaml.safe_load(open(ap.parse_args().config))
    research = yaml.safe_load(open(ROOT / "configs" / "model_config.yaml"))["project"]["research_period"]

    prices = pd.read_parquet(RAW_DIR / "prices.parquet")
    fred_path = RAW_DIR / "fred.parquet"
    fred = pd.read_parquet(fred_path) if fred_path.exists() else \
        pd.DataFrame({"date": pd.to_datetime([]), "series_id": [], "value": []})
    expected = pd.read_csv(ROOT / cfg["universe_file"])["ticker"].tolist() + cfg["benchmarks"]

    p_report, summary = check_prices(prices, expected, cfg["benchmarks"][0], cfg["validation"],
                                     research["start"], research["end"])
    f_report = check_fred(fred, cfg["fred"]["series"], research["end"])
    report = {"prices": p_report, "fred": f_report}

    summary.to_csv(RAW_DIR / "ticker_summary.csv", index=False)
    with open(RAW_DIR / "validation_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    errors = p_report["errors"] + f_report["errors"]
    for line in errors:
        print(f"ERROR   {line}")
    for line in p_report["warnings"] + f_report["warnings"]:
        print(f"WARNING {line}")
    print(f"{len(errors)} errors. Details: data/raw/validation_report.json, data/raw/ticker_summary.csv")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
