# Equity Return Predictability
### US Equity Cross-sectional Return Prediction Benchmark

**Can machine-learning models predict which US large-cap stocks will beat the market over the next
five trading days?** This project follows the main framework of Gu, Kelly & Xiu (2020),
*Empirical Asset Pricing via Machine Learning* (GKX), and adapts it to a daily, short-horizon
setting. It benchmarks three baselines, four linear models and three tree ensembles on 120 S&P 500
stocks (2015–2025) under a leakage-controlled nested walk-forward design.

**About this project.** This is a learning project for applying machine learning to stock-return
prediction with a rigorous research workflow: a fixed protocol, leakage tests, honest baselines and
significance tests. **This is Stage 1**, the most basic version, using only price, volume and market
data. Later stages will add company fundamentals and LLM-based market sentiment, and refine the
methodology (see [Roadmap](#roadmap)).

**Stage 1 finding:** none of the models predicts 5-day market-adjusted returns better than simply
predicting zero. More flexible models do worse, and their small positive ranking signal
(Rank IC ≈ 0.01) is not statistically significant.

## Key results

Outer-test years 2020–2025, 331,900 stock-days. R²_OOS is measured against predicting zero;
DM p is the modified Diebold-Mariano test of each model's squared loss against the zero predictor
(Newey-West, 4 lags). Full tables: [`reports/v1_results.md`](reports/v1_results.md).

<!-- RESULTS_TABLE -->
| Model | R²_OOS | Rank IC | IC t | DM p |
|---|---:|---:|---:|---:|
| Zero predictor | +0.00% | – | – | – |
| Global historical mean | -0.01% | – | – | 0.24 |
| Stock historical mean | -0.20% | 0.0109 | 1.06 | 0.03 |
| OLS | -2.18% | 0.0138 | 1.41 | 0.25 |
| Ridge | -0.01% | 0.0094 | 0.78 | 0.97 |
| Lasso | -0.14% | 0.0125 | 1.05 | 0.72 |
| ElasticNet | -0.14% | 0.0138 | 1.19 | 0.69 |
| Random Forest | -2.30% | 0.0098 | 1.47 | 0.13 |
| XGBoost | -1.53% | 0.0085 | 0.93 | 0.15 |
| LightGBM | -1.76% | 0.0093 | 1.06 | 0.21 |
<!-- /RESULTS_TABLE -->

1. **No model beats the zero predictor.** The best models (Ridge, global mean) tie with it;
   Ridge's validation-selected penalty shrinks it almost to a constant. No improvement is significant.
2. **Flexibility hurts.** OLS and the three tree ensembles lose 1.5–2.3% of R². Most of the loss
   comes from 2020, when their errors grew sharply in the COVID volatility (Random Forest: −7.7% that year).
3. **The ranking signal is small and unstable.** Mean daily Rank IC is about 0.01 for most models,
   with t-statistics below 1.5. It is negative in 2020 and 2022 and highest in 2025 (about 0.05).
4. **Tuning favours the simplest models.** Inner validation keeps choosing the shallowest trees,
   the smallest learning rate and the fewest boosting rounds in the search space, which suggests the signal is too weak for complex
   models. This matches the literature: GKX report monthly R² of about 0.4% using far richer
   predictors and a much larger universe.

### What the models rely on

Feature importance on the outer-test years ([`reports/v1_feature_importance.md`](reports/v1_feature_importance.md)):

- **Volatility drives almost all of the ranking signal.** Shuffling the momentum-and-volatility
  family removes most of the Rank IC in every model (−0.005 to −0.011). The top feature is `vol_60d`.
- **That signal is mostly market beta, not stock selection.** The target subtracts SPY but is not
  beta-adjusted. High-volatility stocks tend to have high beta, so ranking on `vol_60d` works when
  the market rises over the next five days (Rank IC +0.13) and fails when it falls (−0.16).
  The 2023–2025 bull market explains the better recent years.
- **Market-context features add error.** XGBoost and LightGBM attribute about 35–39% of their
  SHAP mass to VIX, yields and index returns, yet shuffling those features lowers their MSE.
  As expected, these features cannot change within-date rankings in the linear models.
- **Short-term reversal appears in the linear models.** `ret_5d` gets a negative coefficient.

## Relation to GKX (2020)

| | GKX | This project |
|---|---|---|
| Prediction function | One model pooled across all stocks | Same |
| Sample splitting | Chronological training, validation and test periods, refit every year; no random CV | Same, as nested expanding walk-forward folds |
| Tuning | Choose hyperparameters on the validation period only | Same (randomized search, inner-validation MSE) |
| Loss and metrics | Squared error; out-of-sample R² against zero; Diebold-Mariano tests | Same, plus daily Rank IC |
| Model families | Linear, penalized linear, dimension reduction, random forest, boosted trees, neural networks | Linear, penalized linear, random forest, boosted trees |
| Frequency and horizon | Monthly, 1-month return | **Daily, 5-day return minus SPY** |
| Universe | About 30,000 US stocks, 1957–2016 | **120 large-cap stocks, 2015–2025** |
| Predictors | 94 firm characteristics × 8 macro variables, plus industry dummies | **27 price, volume and market features** |
| Economic evaluation | Long-short portfolios | Not in Stage 1 (prediction only) |

The adaptations make the benchmark feasible on free daily data. They also change the question
from monthly characteristics-based pricing to short-horizon, price-based prediction. Details are in
[protocol section 2](docs/experimental_protocol.md#2-gkx-methodological-reference-and-project-adaptations).

## Methodology

- **Universe:** 120 stocks drawn from current S&P 500 constituents, stratified by sector and
  filtered on 2014 liquidity (see [Limitations](#limitations-of-stage-1)).
- **Data:** daily prices from yfinance (June 2014 – January 2026); VIX and Treasury yields from FRED.
- **Target:** 5-day close-to-close return minus SPY over the same dates.
- **Features:** 27 predictors in five families: returns, momentum and volatility, volume and
  liquidity, market context, and cross-sectional ranks. Formulas are in
  [`configs/feature_config.yaml`](configs/feature_config.yaml).
- **Validation:** six expanding outer folds (test years 2020–2025) with annual inner folds from 2018.
  Labels that overlap a boundary are purged, and inner validation never touches outer-test prices.
  Tests prove that no feature or tuning step uses future data.
- **Models:** zero / global mean / stock mean baselines, OLS, Ridge, Lasso, ElasticNet,
  Random Forest, XGBoost and LightGBM. Each model is tuned by randomized search on inner-validation
  MSE ([`configs/model_config.yaml`](configs/model_config.yaml)).

Full design: [`docs/experimental_protocol.md`](docs/experimental_protocol.md).
Decisions and deviations: [`docs/decisions.md`](docs/decisions.md).

## Setup
```bash
conda env create -f environment.yml
conda activate fml
```

Without conda: `python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.
When adding a package: install it, pin it in `requirements.txt`, then `conda env update -f environment.yml`.

## Pipeline
```bash
python -m src.data.universe        # V1 universe -> data/universe/ (already committed)
python -m src.data.download        # M1: prices (yfinance) + FRED -> data/raw/  (needs FRED_API_KEY in .env)
python -m src.data.validate        # M1: data-quality report
python -m src.features.build       # M2: 27 features + 5-day excess-return target -> data/processed/panel.parquet
python -m src.validation.splits    # M3: print the nested walk-forward splits
python -m src.models.run           # M4: baselines + 7 models, randomized search, outer-test predictions
python -m src.evaluation.report    # M4: reports/v1_results.md
pytest -q
```

```
configs/      data, feature and model rules (YAML)
data/         universe registry (versioned); raw/ and processed/ are regenerated, not committed
src/          pipeline code, one runnable module per step
experiments/  per-run outputs (metrics and selected parameters; predictions are not committed)
reports/      results
tests/        leakage, split, feature and model tests
docs/         protocol and decision log
```

## Limitations of Stage 1
Stage 1 corresponds to protocol version V1. It uses a fixed technical cohort for a reproducible model benchmark. Results describe these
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

## Roadmap

| Stage | Focus | Status |
|---|---|---|
| **1. Price-based baseline** | 27 price, volume and market features; 10 models; nested walk-forward validation |  Done |
| 2. Company fundamentals | Financial-statement features from SEC EDGAR (XBRL), aligned to filing dates to avoid look-ahead | Planned |
| 3. LLM market sentiment | Use an LLM to score sentiment in news, earnings calls and filings, and add the scores as factors. Each text is aligned to its publication time. Because the LLM may already know later events from its training data, the test periods must start after its knowledge cutoff (or company names must be masked) | Planned |
| 4. Methodology iterations | Beta-adjusted target (Stage 1 importance shows the ranking signal is mostly beta); longer horizons (e.g. 20 days); cross-sectional rank targets; point-in-time universe with delisted stocks; neural networks; GKX-style long-short portfolio analysis | Planned |

Each stage keeps the Stage 1 protocol and test suite. Any change is recorded in the
[decision log](docs/decisions.md), so later results stay comparable with this baseline.
