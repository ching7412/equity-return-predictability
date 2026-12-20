"""M1: download raw daily prices (yfinance) and macro series (FRED).

Usage:  python -m src.data.download [--config configs/data_config.yaml]

Outputs (data/raw/, not committed):
  prices.parquet          long format: date, ticker, open, high, low, close, adj_close, volume,
                          dividends, stock_splits. `close` is split-adjusted only; `adj_close`
                          is split + dividend adjusted.
  fred.parquet            long format: date, series_id, value (observation date, not publish date)
  download_manifest.yaml  download time, package versions, row counts, missing tickers
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import os
import time
from pathlib import Path

import pandas as pd
import requests
import yaml

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"

PRICE_COLS = {"Open": "open", "High": "high", "Low": "low", "Close": "close", "Adj Close": "adj_close",
              "Volume": "volume", "Dividends": "dividends", "Stock Splits": "stock_splits"}


def to_long(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """yfinance wide frame (ticker, field) columns -> long frame, one row per ticker-date."""
    parts = []
    for t in tickers:
        if t not in raw.columns.get_level_values(0):
            continue
        df = raw[t].rename(columns=PRICE_COLS).dropna(subset=["close"])
        if len(df):
            parts.append(df.reindex(columns=list(PRICE_COLS.values())).assign(ticker=t))
    out = pd.concat(parts).rename_axis("date").reset_index()
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
    out[["dividends", "stock_splits"]] = out[["dividends", "stock_splits"]].fillna(0.0)
    return out[["date", "ticker", *PRICE_COLS.values()]].sort_values(["ticker", "date"], ignore_index=True)


def download_prices(tickers: list[str], start: str, end: str, cfg: dict) -> pd.DataFrame:
    import yfinance as yf

    end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    kw = dict(start=start, end=end_excl, auto_adjust=cfg["auto_adjust"], actions=cfg["actions"],
              group_by="ticker", progress=False, threads=True)
    prices = to_long(yf.download(tickers, **kw), tickers)
    missing = sorted(set(tickers) - set(prices["ticker"]))
    if missing:  # one retry: yfinance drops tickers on transient errors
        raw = yf.download(missing, **kw)
        if len(raw):
            prices = pd.concat([prices, to_long(raw, missing)], ignore_index=True)
    return prices


def parse_fred_csv(text: str, series_id: str) -> pd.DataFrame:
    """FRED graph CSV -> long frame. FRED marks missing observations with '.'."""
    df = pd.read_csv(io.StringIO(text), na_values=".")
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.assign(series_id=series_id)[["date", "series_id", "value"]]


def fred_api_key() -> str | None:
    """FRED_API_KEY from the environment or the project's .env file (never committed)."""
    if os.environ.get("FRED_API_KEY"):
        return os.environ["FRED_API_KEY"]
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "FRED_API_KEY" and value.strip():
                return value.strip().strip("'\"")
    return None


def _get(url: str, params: dict, attempts: int = 3) -> requests.Response:
    for i in range(attempts):
        try:
            r = requests.get(url, params=params, headers={"User-Agent": "Mozilla/5.0 (research script)"},
                             timeout=90)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if i == attempts - 1:
                raise
            time.sleep(5 * (i + 1))


def download_fred(series: list[str], start: str, end: str, cfg: dict) -> pd.DataFrame:
    """Official API when FRED_API_KEY is set (reliable); otherwise the public graph CSV."""
    key, parts = fred_api_key(), []
    for sid in series:
        if key:
            obs = _get(cfg["api_url"], {"series_id": sid, "api_key": key, "file_type": "json",
                                        "observation_start": start, "observation_end": end}).json()
            df = pd.DataFrame(obs["observations"])[["date", "value"]]
            parts.append(parse_fred_csv(df.to_csv(index=False), sid))
        else:
            parts.append(parse_fred_csv(_get(cfg["url"], {"id": sid, "cosd": start, "coed": end}).text, sid))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "data_config.yaml"))
    cfg = yaml.safe_load(open(ap.parse_args().config))
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    universe = pd.read_csv(ROOT / cfg["universe_file"])
    tickers = universe["ticker"].tolist() + cfg["benchmarks"]

    prices = download_prices(tickers, cfg["start"], cfg["end"], cfg["prices"])
    prices.to_parquet(RAW_DIR / "prices.parquet", index=False)  # save before FRED can fail
    print(f"prices saved: {len(prices):,} rows")
    fred = download_fred(cfg["fred"]["series"], cfg["start"], cfg["end"], cfg["fred"])
    fred.to_parquet(RAW_DIR / "fred.parquet", index=False)

    import yfinance as yf
    missing = sorted(set(tickers) - set(prices["ticker"]))
    manifest = {
        "downloaded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "config": cfg,
        "versions": {"yfinance": yf.__version__, "pandas": pd.__version__},
        "prices": {"rows": len(prices), "tickers": int(prices["ticker"].nunique()),
                   "first_date": str(prices["date"].min().date()),
                   "last_date": str(prices["date"].max().date()), "missing_tickers": missing},
        "fred": {sid: {"rows": int(len(g)), "non_missing": int(g["value"].notna().sum()),
                       "last_date": str(g["date"].max().date())}
                 for sid, g in fred.groupby("series_id")},
    }
    with open(RAW_DIR / "download_manifest.yaml", "w") as f:
        yaml.safe_dump(manifest, f, sort_keys=False)

    print(f"prices: {len(prices):,} rows, {prices['ticker'].nunique()} tickers, "
          f"{manifest['prices']['first_date']} -> {manifest['prices']['last_date']}")
    print(f"missing tickers: {missing or 'none'}")
    for sid, m in manifest["fred"].items():
        print(f"FRED {sid}: {m['non_missing']} obs, last {m['last_date']}")


if __name__ == "__main__":
    main()
