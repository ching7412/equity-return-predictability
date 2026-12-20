# US Equity Cross-sectional Return Prediction Benchmark

## Setup
```bash
conda env create -f environment.yml
conda activate fml
```

Without conda: `python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.
When adding a package: install it, pin it in `requirements.txt`, then `conda env update -f environment.yml`.

## Project layout
```
configs/      experiment & data rules (YAML)
data/         universe registry (versioned); raw/ & processed/ are regenerated, not committed
src/          pipeline code, one runnable module per step
notebooks/    exploration & result analysis
experiments/  per-run outputs (config, predictions, metrics)
reports/      figures & findings
tests/        unit tests (leakage, target, features)
```

## Universe V1 (fixed cohort)
```bash
python -m src.data.universe     # -> data/universe/
pytest -q
```
Rules live in `configs/universe_config.yaml`: current S&P 500 → ≥252 trading days of history
and 60-day ADV ≥ $20M as of 2014-12-31 → one share class per company → 120 stocks allocated
by sector (proportional, min 4) → per sector 70% top-ADV + 30% random (seed 42).

## Limitations of V1
V1 is a fixed technical cohort for a reproducible model benchmark. Results describe these
120 stocks, not the historical US equity market.

1. **Survivorship and membership look-ahead bias.** Candidates are the *current* (2026)
   S&P 500 constituents. Companies that left the index after 2014 are missing, and companies
   that joined later can be selected even though that was unknowable in 2014.
2. **Retrospective sector mapping.** Sectors use the current GICS classification. For example,
   Communication Services did not exist before 2018. This affects sector allocation and
   `relative_sector_ret_20d`.
3. **Large, liquid stocks only.** Findings may not generalize to small caps or the broad market.
4. **Data vendor.** Prices come from yfinance (unofficial). Its adjusted-close and
   corporate-action conventions are still being verified.
5. **Close-to-close target.** The 5-day target assumes entry at the close on day *t*, which is
   not an executable trade.
6. **Provisional macro lag.** Treasury yields (DGS10, DGS2) are lagged one day as a
   conservative rule; actual FRED publication timing is not yet verified.

A point-in-time universe with historical constituents and delisted stocks is planned as a
separate version. See [`docs/experimental_protocol.md`](docs/experimental_protocol.md) for the
full research design and [`docs/decisions.md`](docs/decisions.md) for the decision log.
