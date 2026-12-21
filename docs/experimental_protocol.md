# Experimental Protocol

## US Equity Cross-sectional Return Prediction Benchmark

- **Protocol version:** V1
- **Research period:** 2015-01-01 to 2025-12-31
- **Market:** United States
- **Universe:** US_Equity_120
- **Benchmark:** SPY
- **Observation frequency:** Daily
- **Prediction horizon:** Five trading days
- **Primary reference:** Gu, Kelly, and Xiu (2020), *Empirical Asset Pricing via Machine Learning* (GKX)

This document records the V1 research design and the decisions made so far. The accompanying `configs/model_config.yaml` is the machine-readable configuration for candidate models, search spaces, and evaluation settings.

---

## 1. Research Objective

The project evaluates whether machine-learning models can predict the next five trading days' market-adjusted excess returns of individual US equities using daily market information.

**Research question**

> Can machine learning models predict the next five trading days' market-adjusted excess returns of individual US equities using daily market information?

V1 is a **return-prediction benchmark**, not a trading-strategy study. It does not construct portfolios, simulate long-only or long-short strategies, or claim that a predicted positive or negative excess return is directly tradable.

## 2. GKX Methodological Reference and Project Adaptations

GKX is the primary methodological reference for this project. Its relevant principles are:

1. Estimate a common prediction function across a pooled panel rather than estimating an unrelated model for every security.
2. Preserve the chronological order of training, validation, and testing data.
3. Use validation-sample performance to select hyperparameters; do not use the final test sample for model selection.
4. Re-estimate model parameters for each candidate hyperparameter setting.
5. Use squared prediction error as the principal estimation and model-selection benchmark, with robust-loss specifications treated as extensions.

Our adaptations are explicit:

| Topic | GKX design | V1 adaptation | Reason |
|---|---|---|---|
| Data frequency and horizon | Monthly return-prediction setting | Daily data; five-trading-day forward excess return | Matches the project's research question and data design |
| Panel model | Common function estimated across securities and time | Pooled stock-date panel with one shared model per fold | Retains the shared-function principle while using our smaller fixed cohort |
| Validation | Chronological training / validation / testing with recursive annual updates | Nested expanding-window walk-forward validation | Provides repeated outer test years and a time-ordered inner tuning procedure |
| Model list | OLS, ENet, dimension-reduction, spline/Group Lasso, RF, GBRT, neural networks and variants | Three baselines, OLS, Ridge, Lasso, ElasticNet, RF, XGBoost, LightGBM | Focuses on models selected for this project's scale and implementation scope |
| Main loss | Squared error; selected Huber extensions | MSE for the primary comparison; Huber as a separate robustness experiment | Keeps the main model comparison interpretable |
| Economic evaluation | Includes portfolio-level analysis | No portfolio construction or portfolio-performance analysis | V1 is intentionally prediction-focused |

The project's model list and daily five-day horizon are adaptations, not claims about the exact GKX specifications. In particular, XGBoost and LightGBM are our chosen boosting implementations; they should not be described as the exact GBRT implementation used by GKX.

## 3. Universe and Sample Definition

### 3.1 Fixed V1 universe

- Universe name: `US_Equity_120`.
- Candidate pool: current S&P 500 constituent list obtained from Wikipedia.
- Selection date recorded in the universe configuration: 2014-12-31.
- Selection size: 120 equities.
- Liquidity metric: 60-day average dollar volume.
- Minimum average dollar volume: USD 20 million.
- Minimum history: 252 trading days.
- Sector allocation: minimum four stocks per sector where the selection procedure permits.
- Selection mix: approximately 70% sector-level liquidity leaders and 30% random selections.
- Random seed: 42.

### 3.2 Survivorship-bias limitation

The current S&P 500 constituent list is not a point-in-time list of constituents as of 2014-12-31. It omits companies that subsequently left the index and can include companies that entered after the stated selection date. Consequently, the fixed V1 cohort has survivorship and look-ahead limitations and must not be described as a historically representative, bias-free S&P 500 universe.

V1 is a fixed technical cohort for a reproducible model benchmark. A future point-in-time universe (including historical constituents and delisted securities) should be treated as a separate universe version and research extension, not silently substituted into V1.

Current sector classifications may also differ from historical classifications; the 2018 Communication Services sector reclassification is one example. Record the sector taxonomy and its date when preparing the final universe documentation.

## 4. Observation Timing and Target Construction

### 4.1 Observation timing

An observation at date \(t\) is formed after the market close on trading day \(t\). Features must use information available by that close. The target is realized over the next five trading sessions, from the close at \(t\) to the close at \(t+5\).

This is a **Close-to-Close** prediction target. It is not an Open-to-Open executable holding-period return and does not model order execution.

### 4.2 Target definition

For stock \(i\):

\[
R_{i,t}^{(5)} = \frac{AdjClose_{i,t+5}}{AdjClose_{i,t}} - 1.
\]

For the SPY benchmark:

\[
R_{SPY,t}^{(5)} = \frac{AdjClose_{SPY,t+5}}{AdjClose_{SPY,t}} - 1.
\]

The prediction target is the difference between the two compounded five-session returns:

\[
y_{i,t} = R_{i,t}^{(5)} - R_{SPY,t}^{(5)}.
\]

This is a simple-return difference, not a difference in average daily returns and not a log-return difference.

### 4.3 Corporate actions and data integrity

- Use a consistent adjustment convention for stock prices and SPY.
- The intended target represents a total-return-style measure, including dividend and split adjustments, subject to confirmation of the selected vendor's adjusted-close definition.
- Split adjustments are necessary to avoid artificial price discontinuities. Dividend adjustments avoid treating ex-dividend price changes as if they were entirely investment losses.
- Preserve raw OHLCV and corporate-action fields where available for auditability.
- For feature engineering, use only information available at the observation date. Vendor-adjusted historical fields must be checked for adjustment conventions and potential future-information effects.
- Compute forward shifts within each ticker. Align stock and SPY returns on the same start and end trading dates.
- Drop rows with incomplete five-session target windows.
- The final 2025 observations may require price data from early 2026 to complete their labels. This is allowed for ex-post target realization; those 2026 prices must not enter 2025 features or model fitting.

The data vendor is not yet finalized. Yahoo Finance / yfinance has been considered, but its field definitions and adjustment behavior must be verified before the production data pipeline is frozen.

## 5. Feature Construction

The main feature set is constructed as a complete candidate set before feature-importance analysis. V1 does **not** use progressive feature-family addition as its primary feature-design strategy.

Candidate feature families currently specified:

| Family | Candidate features |
|---|---|
| Baseline | `ret_1d`, `ret_5d` |
| Momentum and volatility | `ret_10d`, `ret_20d`, `ret_60d`, `close_ma20_ratio`, `close_ma60_ratio`, `vol_5d`, `vol_20d`, `vol_60d`, `downside_vol_20d` |
| Volume and liquidity | `volume_ma20_ratio`, `volume_change_1d`, `dollar_volume_ma20`, `amihud_20d` |
| Market context | `spy_ret_5d`, `spy_ret_20d`, `qqq_ret_5d`, `vix_level`, `vix_change_5d`, `yield_10y`, `yield_spread` |
| Cross-sectional | `ret_5d_rank`, `ret_20d_rank`, `vol_20d_rank`, `volume_ratio_rank`, `relative_sector_ret_20d` |

Interaction terms may be considered where economically or statistically motivated, but V1 will not create a large brute-force interaction expansion by default. The GKX use of interactions between firm characteristics and macro predictors is an important reference point; our interaction design must be explicitly specified and justified rather than assumed to be identical to GKX.

Feature importance is a separate interpretation stage. Candidate methods include permutation importance, SHAP where computationally appropriate, and feature-family/group-level importance. Correlated predictors can make individual-feature importance unstable, so interpretations should be cautious.

## 6. Nested Walk-forward Validation

### 6.1 General principle

All splits are chronological. Do not use shuffled random K-fold cross-validation. The split unit is **observation date**, not an individual stock-date row: all stocks observed on the same date must belong to the same partition.

The outer loop estimates genuine out-of-sample performance. The inner loop selects hyperparameters. The outer test year must not influence feature preprocessing, model fitting, hyperparameter search, or early stopping.

### 6.2 Outer folds

The outer test period consists of six calendar years, with an expanding training window:

| Outer fold | Outer training observation years | Outer test year |
|---|---|---|
| 1 | 2015–2019 | 2020 |
| 2 | 2015–2020 | 2021 |
| 3 | 2015–2021 | 2022 |
| 4 | 2015–2022 | 2023 |
| 5 | 2015–2023 | 2024 |
| 6 | 2015–2024 | 2025 |

The training period expands by one year after each completed outer test year. A previously tested year may enter the training data of a later outer fold because its outcomes would then be historically observable.

### 6.3 Inner validation folds

Inner validation begins in 2018 and advances one calendar year at a time. For each outer fold, use all eligible inner validation years from 2018 through the year immediately before the outer test year.

Examples:

- Outer fold 1 (test 2020): train 2015–2017, validate 2018; then train 2015–2018, validate 2019.
- Outer fold 2 (test 2021): the same folds plus train 2015–2019, validate 2020.
- Continue this expanding pattern for later outer folds.

The inner training window always starts in 2015 and expands forward.

### 6.4 Purging and label-boundary control

Because each target uses the next five trading sessions, observations close to a split boundary can have labels that extend into the next partition. A year-based split alone is insufficient.

Apply the following strict rule at every training-to-validation and training-to-test boundary:

\[
\max(Train.label\_end\_date) < \min(NextPeriod.observation\_date).
\]

In practical terms:

1. Purge any training observation whose `label_end_date` is on or after the first observation date of the next period.
2. Apply this rule between every Inner Training set and its Inner Validation set.
3. Apply it between Outer Training and Outer Test.
4. **Also truncate each Inner Validation set at the outer test boundary:** an inner-validation observation is eligible only if its `label_end_date` is strictly before the first outer-test observation date. This prevents, for example, a late-2019 validation label from using 2020 prices when tuning the model that is supposed to be tested in 2020.
5. Perform the comparison using actual trading dates and the stored `label_end_date`, not a fixed number of calendar days.

No additional embargo is specified for V1. Strict expanding-window chronology prevents training on observations from after the validation or test period. This does not remove the need for purging the overlapping forward labels.

### 6.5 Preprocessing and leakage prevention

- Fit every scaler, imputer, transformation, or data-dependent preprocessing step using only the relevant training partition.
- Apply the fitted transformation to its validation or test partition without refitting.
- During inner tuning, preprocessing is refit separately within each Inner Training fold.
- After selecting hyperparameters, refit preprocessing on the full eligible Outer Training data before fitting the final outer-fold model.
- Never calculate historical-mean baselines using validation or test targets.
- Do not use future observations to calculate features at date \(t\).

### 6.6 Hyperparameter selection and outer refit

For each outer fold and each tunable model:

1. Generate candidate hyperparameter combinations using the predeclared search space and search budget.
2. For every candidate and every eligible Inner Validation fold, fit preprocessing on Inner Training data, train the model, predict the Inner Validation observations, and calculate validation MSE.
3. Within each validation year, calculate cross-sectional MSE for each observation date and average those daily values to obtain the fold MSE.
4. Calculate the arithmetic mean of the Inner Fold MSE values. Select the candidate with the lowest mean.
5. Refit preprocessing and the selected model using the full eligible Outer Training data.
6. Evaluate the refitted model on the Outer Test year once.

All candidate scores and selected parameters must be saved. Outer Test results must not be used to revise the search space or select a different candidate for that same fold.

## 7. Candidate Models

V1 contains **10 prediction methods**: three baselines and seven fitted regression models.

### 7.1 Baselines

| Baseline | Prediction rule | Purpose |
|---|---|---|
| Zero Predictor | Predict 0 for every stock-date observation | Tests whether a model improves on no expected market-adjusted excess return |
| Global Historical Mean | Predict the mean target across all training stock-date observations | Simple pooled historical-average benchmark |
| Stock-specific Historical Mean | Predict each ticker's own mean target in the training data | Tests whether ticker-level historical average differences add predictive value |

For inner validation, calculate each historical mean from that Inner Fold's training labels only. For the outer test, calculate it from the eligible Outer Training labels only. If a ticker has no eligible training labels, use the global training mean as its fallback.

### 7.2 Linear models

| Model | Main specification | Hyperparameter tuning |
|---|---|---|
| OLS | Ordinary least squares | None |
| Ridge | Squared error with L2 penalty | `alpha` |
| Lasso | Squared error with L1 penalty | `alpha` |
| ElasticNet | Squared error with combined L1/L2 penalty | `alpha`, `l1_ratio` |

Ridge, Lasso, and ElasticNet use standardized features. The scaler is fitted on training data only. OLS is also specified with standardized features for a consistent linear-model preprocessing pipeline; with an intercept and no penalty, scaling does not change fitted values in exact arithmetic, but it supports consistent numerical handling.

### 7.3 Tree-based models

| Model | Main specification | Main complexity controls |
|---|---|---|
| Random Forest | Bagged regression trees (XGBoost random-forest mode, see below) | `n_estimators`, `max_depth`, `colsample_bynode` (= `max_features`), `min_child_weight` (= `min_samples_leaf`) |
| XGBoost | Gradient-boosted regression trees | `n_estimators`, `max_depth`, `learning_rate`, `min_child_weight`, `subsample`, `colsample_bytree`, `reg_lambda` |
| LightGBM | Gradient-boosted regression trees | `n_estimators`, `num_leaves`, `max_depth`, `learning_rate`, `min_child_samples`, `feature_fraction`, `bagging_fraction`, `reg_lambda` |

Tree-based models do not require standard feature scaling. Any imputation or other data-dependent preprocessing must still be fitted using training data only. Random Forest uses row subsampling in V1. **Revision 2026-12-20 (open item 4):** the original sklearn `RandomForestRegressor` needed roughly 5–10 hours for the search budget, so before any Random Forest result was produced it was replaced by `xgboost.XGBRFRegressor` (one bagged forest, learning rate 1, no L2 penalty, 4,096 histogram bins). Rows are subsampled at 63.2% without replacement, which matches the expected unique share of a bootstrap sample. On the same training data, its predictions correlate 0.965 with sklearn's (sklearn seed-to-seed: 0.98). The search values are unchanged. LightGBM bagging is enabled with `bagging_freq=1`; invalid `num_leaves` / `max_depth` combinations must be rejected.

The exact parameter ranges and search budgets are maintained in `configs/model_config.yaml`.

## 8. Hyperparameter Search Protocol

### 8.1 GKX principle

GKX uses time-ordered validation performance to adaptively select model hyperparameters. Each candidate setting is estimated using the training sample and evaluated on the validation sample. The test sample is reserved for final out-of-sample evaluation.

V1 follows this principle through the inner folds of the nested walk-forward design. It does not use shuffled random cross-validation.

### 8.2 Search strategy and budgets

V1 uses randomized search over predeclared parameter distributions or categorical candidate values. Initial search budgets are:

| Model | Candidate combinations per outer fold |
|---|---:|
| Ridge | 30 |
| Lasso | 30 |
| ElasticNet | 40 |
| Random Forest | 30 |
| XGBoost | 40 |
| LightGBM | 40 |

OLS and the three baselines are not tuned. The search seed is 42. Record every sampled combination and its fold-level scores.

A second, narrower refinement search is not part of the current V1 baseline. It may be added only if its candidate ranges and computational budget are specified before inspecting outer-test results.

### 8.3 Main selection criterion

The main selection criterion is mean Inner Validation MSE. For a validation date \(t\), calculate the cross-sectional mean squared error across eligible stocks:

\[
MSE_t = \frac{1}{N_t}\sum_{i=1}^{N_t}(y_{i,t}-\hat y_{i,t})^2.
\]

The fold MSE is the arithmetic mean of its daily cross-sectional MSE values. The candidate score is the arithmetic mean of the eligible Inner Fold MSE values for that outer fold. This gives each inner validation year equal weight after calculating its within-year daily average.

The same date-level and fold-level aggregation must be used for all candidate models. If missing observations cause different cross-sectional sample sizes, report the eligible stock count by date and ensure model comparisons use the same evaluation rows wherever possible.

### 8.4 Refit and test isolation

After selecting the best hyperparameters, refit the model on the full eligible Outer Training sample. Do not carry fitted parameters from an inner fold into the final outer model. The Outer Test year is used only for final scoring.

V1 treats `n_estimators` as an explicit searched parameter for tree ensembles. Early stopping is disabled in the primary tuning protocol so the same inner validation observations are not simultaneously used to determine a stopping point and rank candidate configurations.

## 9. Objective Functions

### 9.1 Main objective: squared error

The primary model-training objective is squared-error regression (MSE / L2 loss). For regularized linear models, the relevant L1/L2 penalty is added to the squared-error objective. Tree models use their squared-error regression objective.

The primary hyperparameter-selection criterion is also Validation MSE. This provides a common and directly interpretable selection target across the candidate models.

### 9.2 Huber loss robustness experiment

Huber loss is a separate robustness extension, not the default objective for the main model comparison. It is motivated by the heavy tails and extreme observations often present in financial returns.

The robustness experiment will compare squared-error and Huber-based training specifications where suitable, well-defined implementations are available. The Huber threshold \(\xi\) must be selected using inner validation data only. Model coverage, software implementation, and the \(\xi\) search range remain to be finalized before implementation.

Do not imply that all V1 models automatically have a directly comparable Huber implementation. Report this experiment separately from the primary MSE-based model comparison.

## 10. Evaluation Metrics

All evaluation is prediction-focused. Report results for each outer test year and for the pooled outer-test observations.

### 10.1 Prediction accuracy

- **MSE:** mean squared prediction error.
- **RMSE:** square root of MSE, in the target's units.
- **MAE:** mean absolute prediction error.

Use consistent observation rows when comparing models.

### 10.2 Out-of-sample R-squared

The primary benchmark is the Zero Predictor:

\[
R^2_{OOS} = 1 - \frac{\sum (y_{i,t}-\hat y_{i,t})^2}{\sum y_{i,t}^2}.
\]

A positive value indicates lower squared prediction error than predicting zero; a negative value indicates worse performance than the zero benchmark. This is not the conventional in-sample regression \(R^2\).

### 10.3 Cross-sectional ranking

For each observation date, calculate the Spearman rank correlation between predicted and realized excess returns across eligible stocks:

\[
IC_t = SpearmanCorr_i(\hat y_{i,t}, y_{i,t}).
\]

Report:

- Mean daily Rank IC.
- Rank IC information ratio (mean daily IC divided by its standard deviation).
- The annualization convention, if annualized, must be explicitly stated before reporting.

Rank IC is a cross-sectional predictive-ranking metric. It is not a portfolio return and does not by itself establish a profitable trading strategy.

### 10.4 Statistical comparison

Use a modified Diebold-Mariano comparison based on the time series of daily cross-sectional average loss differences between two models. Use Newey-West heteroskedasticity-and-autocorrelation-consistent standard errors.

Because the five-trading-day targets overlap, serial dependence is expected. A Newey-West lag of at least four trading days is the baseline minimum for the overlapping-horizon effect; the exact lag choice and any sensitivity analysis must be recorded in the implementation and report.

The test compares predictive losses; it does not establish economic profitability.

### 10.5 Excluded evaluation

V1 explicitly excludes:

- Portfolio construction.
- Long-only or long-short portfolio backtests.
- Portfolio returns, Sharpe ratios, turnover, transaction costs, and trading profitability claims.

## 11. Feature Importance and Interpretation

Feature importance is conducted after the main model comparison and is not used to revise the outer-test results retrospectively.

Candidate interpretation methods:

- Permutation importance on held-out outer-test data, with careful handling of time and cross-sectional structure.
- SHAP for models and sample sizes where computation is practical.
- Feature-family or group-level importance to reduce overinterpretation of correlated individual predictors.

Because correlated features can substitute for one another, individual permutation or SHAP rankings may be unstable. Report this limitation and avoid interpreting importance as causality.

## 12. Reporting and Reproducibility

For every outer fold, preserve:

- Exact training, validation, and test date ranges.
- Purged observations and the reason for purging.
- Eligible stock counts and date counts.
- Preprocessing parameters fitted on training data.
- All sampled hyperparameter configurations and validation scores.
- Selected hyperparameters.
- Outer-test predictions and realized targets.
- MSE, RMSE, MAE, OOS \(R^2\), and Rank IC metrics.
- Software and package versions, random seeds, and configuration version.

Report both year-by-year outer-test results and aggregate performance. Do not report only one pooled score, because performance may vary materially across market regimes and calendar years.

## 13. Open Decisions Before Production Runs

The following items are intentionally not treated as finalized:

1. Confirm the data vendor and verify adjusted-close, dividend, split, and volume-adjustment semantics.
2. Finalize missing-value handling and imputation rules for each estimator.
3. Verify Ridge, Lasso, and ElasticNet `alpha` ranges after fixing target scale, feature scaling, and package versions.
4. Confirm that the proposed randomized-search budgets are computationally feasible across all outer and inner folds.
5. Specify the annualization convention for Rank IC information ratio.
6. Finalize Huber-capable model implementations and the validation search range for \(\xi\).
7. Confirm the exact Newey-West lag and any sensitivity analysis for the modified Diebold-Mariano test.

Changes to these decisions must be recorded in the decision log and accompanied by a protocol/configuration version update. Do not silently change the protocol after inspecting outer-test results.
