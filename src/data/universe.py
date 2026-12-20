"""Build the fixed-cohort universe (V1).

Usage:  python -m src.data.universe [--config configs/universe_config.yaml]

Pipeline:
  1. candidate pool  : current S&P 500 constituents + GICS sector (Wikipedia)
  2. price history   : daily OHLCV up to selection_date (yfinance, auto_adjust=False)
  3. eligibility     : >= min_history_days of data and ADV60 >= min_dollar_volume
  4. allocation      : proportional to eligible count per sector, min_per_sector floor
  5. selection       : per sector, top leader_fraction by ADV + random sample of the rest
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import math
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml

ROOT = Path(__file__).resolve().parents[2]
UNIVERSE_DIR = ROOT / "data" / "universe"


# ---------- 1. candidate pool ----------
def fetch_sp500_candidates(url: str) -> pd.DataFrame:
    html = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (research script)"}, timeout=30).text
    table = pd.read_html(io.StringIO(html), attrs={"id": "constituents"})[0]
    df = table.rename(columns={"Symbol": "ticker", "Security": "name", "GICS Sector": "sector",
                               "GICS Sub-Industry": "sub_industry", "Date added": "date_added",
                               "CIK": "cik"})
    df["ticker"] = df["ticker"].str.replace(".", "-", regex=False)  # BRK.B -> BRK-B (yfinance format)
    return df[["ticker", "name", "cik", "sector", "sub_industry", "date_added"]]


# ---------- 2. price history ----------
def download_history(tickers: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    raw = yf.download(tickers, start=start, end=end_excl, auto_adjust=False,
                      group_by="ticker", progress=False, threads=True)
    out = {}
    for t in tickers:
        if t in raw.columns.get_level_values(0):
            df = raw[t].dropna(subset=["Close", "Volume"])
            if len(df):
                out[t] = df
    return out


# ---------- 3. eligibility ----------
def compute_stats(history: dict[str, pd.DataFrame], selection_date: str, window: int) -> pd.DataFrame:
    cutoff = pd.Timestamp(selection_date)
    rows = []
    for t, df in history.items():
        df = df[df.index <= cutoff]  # never look past the selection date
        dv = (df["Close"] * df["Volume"]).tail(window)  # split-adjusted close x volume = traded dollars
        rows.append({"ticker": t, "history_days": len(df),
                     "first_date": df.index.min().date() if len(df) else None,
                     "avg_dollar_volume": dv.mean() if len(dv) == window else np.nan})
    return pd.DataFrame(rows)


# ---------- 4. allocation ----------
def allocate_sectors(counts: pd.Series, n_total: int, min_per_sector: int) -> pd.Series:
    """Largest-remainder proportional allocation with a floor, capped by availability."""
    counts = counts[counts > 0]
    if counts.sum() < n_total:
        raise ValueError(f"only {counts.sum()} eligible stocks for {n_total} slots")
    alloc = np.minimum(counts, min_per_sector).astype(int)
    remaining = n_total - alloc.sum()
    while remaining > 0:
        room = counts - alloc
        open_ = room[room > 0].index
        quota = counts[open_] / counts[open_].sum() * remaining
        add = np.minimum(np.floor(quota).astype(int), room[open_])
        if add.sum() == 0:  # hand out leftover seats by largest remainder
            frac = (quota - np.floor(quota)).sort_values(ascending=False, kind="stable")
            add = pd.Series(0, index=open_)
            add[frac.index[:remaining]] = 1
        alloc[open_] += add
        remaining = n_total - alloc.sum()
    return alloc.sort_values(ascending=False)


# ---------- 5. selection ----------
def select_within_sector(sector_df: pd.DataFrame, n: int, leader_fraction: float,
                         rng: np.random.Generator) -> pd.DataFrame:
    df = sector_df.sort_values(["avg_dollar_volume", "ticker"], ascending=[False, True])
    n_lead = min(n, math.ceil(n * leader_fraction))
    leaders = df.iloc[:n_lead].assign(selection_reason="liquidity_leader")
    rest = df.iloc[n_lead:]
    picks = rng.choice(len(rest), size=n - n_lead, replace=False) if n > n_lead else []
    sampled = rest.iloc[sorted(picks)].assign(selection_reason="random_sample")
    return pd.concat([leaders, sampled])


def build_universe(cfg: dict, candidates: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    s = cfg["selection"]
    pool = candidates.merge(stats, on="ticker", how="left")
    pool["eligible"] = (pool["history_days"].fillna(0) >= s["min_history_days"]) & \
                       (pool["avg_dollar_volume"].fillna(0) >= s["min_dollar_volume"])
    eligible = pool[pool["eligible"]].sort_values("ticker")
    if "cik" in eligible:  # one share class per company (e.g. GOOG/GOOGL): keep the most liquid
        eligible = eligible.sort_values("avg_dollar_volume", ascending=False) \
                           .drop_duplicates("cik").sort_values("ticker")
    alloc = allocate_sectors(eligible.groupby("sector").size(), s["n_stocks"], s["min_per_sector"])

    rng = np.random.default_rng(s["random_seed"])
    parts = [select_within_sector(eligible[eligible["sector"] == sec], int(n), s["leader_fraction"], rng)
             for sec, n in sorted(alloc.items())]
    selected = pd.concat(parts).assign(selection_date=s["selection_date"], included=True)
    return pool, selected


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "universe_config.yaml"))
    cfg = yaml.safe_load(open(ap.parse_args().config))
    s = cfg["selection"]
    UNIVERSE_DIR.mkdir(parents=True, exist_ok=True)

    candidates = fetch_sp500_candidates(cfg["candidate_pool"]["url"])
    print(f"candidates: {len(candidates)}")
    history = download_history(candidates["ticker"].tolist(), s["history_start"], s["selection_date"])
    print(f"tickers with price history before {s['selection_date']}: {len(history)}")
    stats = compute_stats(history, s["selection_date"], s["liquidity_window"])

    pool, selected = build_universe(cfg, candidates, stats)
    v = cfg["version"]
    pool.to_csv(UNIVERSE_DIR / "candidate_universe.csv", index=False)
    pool[["ticker", "sector", "sub_industry"]].to_csv(UNIVERSE_DIR / "sector_mapping.csv", index=False)
    selected[["ticker", "name", "sector", "selection_date", "avg_dollar_volume",
              "history_days", "first_date", "selection_reason", "included"]] \
        .to_csv(UNIVERSE_DIR / f"selected_universe_{v}.csv", index=False)

    meta = {k: cfg[k] for k in ("universe_name", "version", "market", "benchmark")}
    meta |= {"candidate_pool": {**cfg["candidate_pool"], "retrieved_at": dt.date.today().isoformat(),
                                "n_candidates": len(pool), "n_eligible": int(pool["eligible"].sum())},
             "selection_method": s, "research_period": cfg["research_period"],
             "sector_allocation": {k: int(v_) for k, v_ in selected["sector"].value_counts().items()},
             "limitations": cfg["limitations"]}
    with open(UNIVERSE_DIR / f"universe_metadata_{v}.yaml", "w") as f:
        yaml.safe_dump(meta, f, sort_keys=False, allow_unicode=True)

    print(f"eligible: {pool['eligible'].sum()}  selected: {len(selected)}")
    print(selected["sector"].value_counts().to_string())


if __name__ == "__main__":
    main()
