"""M2: build the stock-date panel of features and target from data/raw/.

Usage:  python -m src.features.build [--config configs/feature_config.yaml]

Every feature is defined in configs/feature_config.yaml. Computation works on wide
(date x ticker) frames on the SPY trading calendar, over the full download window
(from 2014-06, so 60-day windows are complete on 2015-01-02). The output keeps only
observation dates inside the research period and rows whose 5-day target is complete.

Output (data/processed/, not committed):
  panel.parquet          date, ticker, sector, <27 features>, excess_return_5d, label_end_date
  panel_manifest.yaml    row counts, missing values per feature, input versions
"""
from __future__ import annotations

import argparse
import datetime as dt
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "processed"


# ---------- inputs ----------
def wide(prices: pd.DataFrame, field: str, tickers: list[str], calendar: pd.DatetimeIndex) -> pd.DataFrame:
    sub = prices[prices["ticker"].isin(tickers)]
    return sub.pivot(index="date", columns="ticker", values=field).reindex(index=calendar, columns=tickers)


def fred_on_calendar(fred: pd.DataFrame, series_id: str, calendar: pd.DatetimeIndex, lag: int) -> pd.Series:
    """Latest observation dated <= t (lag 0) or strictly before t (lag 1)."""
    obs = fred[(fred["series_id"] == series_id) & fred["value"].notna()].sort_values("date")
    dates, values = obs["date"].to_numpy(), obs["value"].to_numpy()
    if lag not in (0, 1):
        raise ValueError(f"unsupported FRED lag {lag}")
    idx = np.searchsorted(dates, calendar.to_numpy(), side="right" if lag == 0 else "left") - 1
    out = np.where(idx >= 0, values[np.clip(idx, 0, None)] if len(values) else np.nan, np.nan)
    return pd.Series(out, index=calendar, dtype=float)


# ---------- features ----------
def compute_features(prices: pd.DataFrame, fred: pd.DataFrame, sectors: pd.Series, cfg: dict) -> dict:
    """Return {feature_name: wide frame} in config order, plus the shared inputs under '_'."""
    calendar = pd.DatetimeIndex(sorted(prices.loc[prices["ticker"] == cfg["calendar_ticker"], "date"].unique()))
    tickers = sorted(sectors.index)
    P = wide(prices, "adj_close", tickers, calendar)
    C = wide(prices, "close", tickers, calendar)
    V = wide(prices, "volume", tickers, calendar)
    if cfg.get("zero_volume_is_missing", True):
        V = V.mask(V == 0)
    r = P.pct_change(fill_method=None)

    def bench(t: str) -> pd.Series:
        return wide(prices, "adj_close", [t], calendar)[t]

    def broadcast(s: pd.Series) -> pd.DataFrame:
        return pd.DataFrame(np.repeat(s.to_numpy()[:, None], len(tickers), axis=1), index=calendar, columns=tickers)

    out: dict[str, pd.DataFrame] = {}
    for name, f in cfg["features"].items():
        k, w = f["kind"], f.get("window")
        if k == "return":
            x = P / P.shift(w) - 1
        elif k == "ma_ratio":
            x = P / P.rolling(w).mean() - 1
        elif k == "volatility":
            x = r.rolling(w).std()
        elif k == "downside_vol":
            x = np.sqrt((r.clip(upper=0) ** 2).rolling(w).mean())
        elif k == "volume_ratio":
            x = V / V.rolling(w).mean()
        elif k == "volume_change":
            x = V / V.shift(w) - 1
        elif k == "log_dollar_volume":
            x = np.log((C * V).rolling(w).mean())
        elif k == "log_amihud":
            x = np.log((r.abs() / (C * V)).rolling(w).mean() * 1e6)
        elif k == "market_return":
            b = bench(f["ticker"])
            x = broadcast(b / b.shift(w) - 1)
        elif k == "fred_level":
            x = broadcast(fred_on_calendar(fred, f["series"], calendar, f["lag"]))
        elif k == "fred_change":
            s = fred_on_calendar(fred, f["series"], calendar, f["lag"])
            x = broadcast(s - s.shift(w))
        elif k == "fred_spread":
            a, b = (fred_on_calendar(fred, s, calendar, f["lag"]) for s in f["series"])
            x = broadcast(a - b)
        elif k == "cs_rank":
            x = out[f["source"]].rank(axis=1, pct=True)
        elif k == "sector_relative":
            x = sector_relative(out[f["source"]], sectors)
        else:
            raise ValueError(f"{name}: unknown kind {k!r}")
        out[name] = x.replace([np.inf, -np.inf], np.nan)
    out["_"] = {"calendar": calendar, "tickers": tickers, "P": P}
    return out


def sector_relative(x: pd.DataFrame, sectors: pd.Series) -> pd.DataFrame:
    """x minus the equal-weight mean of the OTHER stocks in its sector on the same date."""
    res = pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    for _, cols in sectors.groupby(sectors).groups.items():
        g = x[list(cols)]
        n_others = g.notna().sum(axis=1).to_numpy()[:, None] - 1
        total = g.sum(axis=1).to_numpy()[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            others_mean = np.where(n_others > 0, (total - g.to_numpy()) / n_others, np.nan)
        res[list(cols)] = g.to_numpy() - others_mean
    return res


# ---------- target ----------
def compute_target(P: pd.DataFrame, spy: pd.Series, horizon: int) -> tuple[pd.DataFrame, pd.Series]:
    """Close-to-close 5-day return minus SPY over the same trading dates (protocol 4.2)."""
    stock = P.shift(-horizon) / P - 1
    bench = spy.shift(-horizon) / spy - 1
    label_end = pd.Series(P.index, index=P.index).shift(-horizon)
    return stock.sub(bench, axis=0), label_end


# ---------- panel ----------
def build_panel(prices: pd.DataFrame, fred: pd.DataFrame, sectors: pd.Series, cfg: dict) -> pd.DataFrame:
    feats = compute_features(prices, fred, sectors, cfg)
    shared = feats.pop("_")
    t = cfg["target"]
    spy = wide(prices, "adj_close", [t["benchmark"]], shared["calendar"])[t["benchmark"]]
    target, label_end = compute_target(shared["P"], spy, t["horizon"])

    cols = {name: x.stack() for name, x in feats.items()}
    cols[t["name"]] = target.stack()
    panel = pd.concat(cols, axis=1).rename_axis(["date", "ticker"]).reset_index()
    panel["label_end_date"] = panel["date"].map(label_end)
    panel.insert(2, "sector", panel["ticker"].map(sectors))
    return panel


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "feature_config.yaml"))
    cfg = yaml.safe_load(open(ap.parse_args().config))
    data_cfg = yaml.safe_load(open(ROOT / "configs" / "data_config.yaml"))
    period = yaml.safe_load(open(ROOT / "configs" / "model_config.yaml"))["project"]["research_period"]

    prices = pd.read_parquet(RAW_DIR / "prices.parquet")
    fred = pd.read_parquet(RAW_DIR / "fred.parquet")
    sectors = pd.read_csv(ROOT / data_cfg["universe_file"]).set_index("ticker")["sector"]

    panel = build_panel(prices, fred, sectors, cfg)
    target = cfg["target"]["name"]
    in_period = panel["date"].between(pd.Timestamp(period["start"]), pd.Timestamp(period["end"]))
    panel = panel[in_period & panel[target].notna()].reset_index(drop=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(OUT_DIR / "panel.parquet", index=False)

    features = list(cfg["features"])
    raw_manifest = yaml.safe_load(open(RAW_DIR / "download_manifest.yaml"))
    manifest = {
        "built_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "feature_config_version": cfg["version"],
        "raw_downloaded_at_utc": raw_manifest["downloaded_at_utc"],
        "rows": len(panel), "tickers": int(panel["ticker"].nunique()), "dates": int(panel["date"].nunique()),
        "first_date": str(panel["date"].min().date()), "last_date": str(panel["date"].max().date()),
        "last_label_end_date": str(panel["label_end_date"].max().date()),
        "rows_with_all_features": int(panel[features].notna().all(axis=1).sum()),
        "missing_per_feature": {c: int(n) for c, n in panel[features].isna().sum().items() if n},
    }
    with open(OUT_DIR / "panel_manifest.yaml", "w") as f:
        yaml.safe_dump(manifest, f, sort_keys=False)

    print(f"panel: {len(panel):,} rows = {manifest['dates']} dates x {manifest['tickers']} tickers, "
          f"{manifest['first_date']} -> {manifest['last_date']}")
    print(f"labels end by {manifest['last_label_end_date']}; "
          f"rows with all {len(features)} features: {manifest['rows_with_all_features']:,}")
    print(f"missing values: {manifest['missing_per_feature'] or 'none'}")


if __name__ == "__main__":
    main()
