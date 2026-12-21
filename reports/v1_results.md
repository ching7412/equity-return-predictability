# V1 results: prediction benchmark

Generated from `experiments/v1_main/` (git `2485dd2`). Outer test years 2020–2025,
331,900 stock-date rows (20 dropped for missing features).
Protocol: [`docs/experimental_protocol.md`](../docs/experimental_protocol.md).

Target: 5-day close-to-close return minus SPY. R²_OOS is measured against predicting zero (protocol 10.2).
Rank IC is the mean daily Spearman correlation; IC IR is not annualized. IC t and the DM test use
Newey-West standard errors with 4 lags (overlapping 5-day targets); DM < 0 means lower loss than zero.

## Pooled outer-test results (2020–2025)

| model | MSE ×1e4 | R²_OOS | MAE ×1e2 | Rank IC | IC IR | IC t (NW) | DM vs zero | DM p |
|---|---|---|---|---|---|---|---|---|
| zero_predictor | 17.6259 | 0.0000 | 2.8952 | – | – | – | – | – |
| global_historical_mean | 17.6285 | -0.0001 | 2.8961 | – | – | – | 1.1851 | 0.2362 |
| stock_specific_historical_mean | 17.6612 | -0.0020 | 2.8980 | 0.0109 | 0.0506 | 1.0632 | 2.1176 | 0.0344 |
| ols | 18.0098 | -0.0218 | 2.9112 | 0.0138 | 0.0615 | 1.4147 | 1.1497 | 0.2505 |
| ridge | 17.6285 | -0.0001 | 2.8992 | 0.0094 | 0.0354 | 0.7827 | 0.0395 | 0.9685 |
| lasso | 17.6498 | -0.0014 | 2.9023 | 0.0125 | 0.0472 | 1.0510 | 0.3609 | 0.7182 |
| elastic_net | 17.6511 | -0.0014 | 2.9020 | 0.0138 | 0.0530 | 1.1864 | 0.4008 | 0.6886 |
| random_forest | 18.0307 | -0.0230 | 2.9185 | 0.0098 | 0.0639 | 1.4674 | 1.5076 | 0.1319 |
| xgboost | 17.8949 | -0.0153 | 2.9202 | 0.0085 | 0.0417 | 0.9267 | 1.4490 | 0.1475 |
| lightgbm | 17.9367 | -0.0176 | 2.9220 | 0.0093 | 0.0468 | 1.0626 | 1.2678 | 0.2051 |

Best R²_OOS other than the zero predictor: **ridge** (-0.0147%).

## R²_OOS by outer test year

| model | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|
| zero_predictor | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| global_historical_mean | 0.0000 | 0.0001 | 0.0004 | -0.0014 | -0.0007 | 0.0000 |
| stock_specific_historical_mean | 0.0016 | -0.0060 | -0.0087 | 0.0002 | -0.0008 | -0.0015 |
| ols | -0.0570 | -0.0147 | -0.0145 | -0.0022 | -0.0003 | 0.0012 |
| ridge | -0.0010 | 0.0007 | -0.0000 | -0.0010 | 0.0003 | 0.0008 |
| lasso | 0.0001 | -0.0104 | 0.0002 | -0.0012 | -0.0003 | 0.0004 |
| elastic_net | -0.0000 | -0.0115 | -0.0005 | -0.0010 | 0.0002 | 0.0011 |
| random_forest | -0.0766 | -0.0000 | 0.0001 | -0.0008 | 0.0041 | 0.0005 |
| xgboost | -0.0472 | -0.0010 | -0.0031 | -0.0052 | 0.0025 | 0.0006 |
| lightgbm | -0.0551 | -0.0008 | -0.0038 | -0.0034 | 0.0024 | 0.0003 |

## Mean Rank IC by outer test year

| model | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|
| zero_predictor | – | – | – | – | – | – |
| global_historical_mean | – | – | – | – | – | – |
| stock_specific_historical_mean | 0.0698 | 0.0055 | -0.0542 | 0.0236 | 0.0128 | 0.0073 |
| ols | 0.0178 | -0.0037 | 0.0118 | 0.0115 | -0.0032 | 0.0485 |
| ridge | -0.0030 | 0.0030 | -0.0128 | 0.0300 | -0.0118 | 0.0517 |
| lasso | -0.0136 | 0.0011 | -0.0068 | 0.0196 | 0.0135 | 0.0614 |
| elastic_net | -0.0139 | 0.0017 | -0.0097 | 0.0198 | 0.0221 | 0.0631 |
| random_forest | 0.0074 | -0.0099 | -0.0041 | 0.0062 | 0.0043 | 0.0548 |
| xgboost | -0.0109 | -0.0000 | -0.0155 | 0.0217 | 0.0003 | 0.0561 |
| lightgbm | -0.0104 | 0.0080 | -0.0055 | 0.0091 | 0.0041 | 0.0506 |

## Selected hyperparameters by outer fold

- **ridge**
  - 2020: `{"alpha": 0.7622431129690929}`
  - 2021: `{"alpha": 7.613357149424471}`
  - 2022: `{"alpha": 7.613357149424471}`
  - 2023: `{"alpha": 7.613357149424471}`
  - 2024: `{"alpha": 7.613357149424471}`
  - 2025: `{"alpha": 7.613357149424471}`
- **lasso**
  - 2020: `{"alpha": 0.0002309044648709163}`
  - 2021: `{"alpha": 8.428241134430858e-05}`
  - 2022: `{"alpha": 0.001340157400042114}`
  - 2023: `{"alpha": 0.001340157400042114}`
  - 2024: `{"alpha": 0.001340157400042114}`
  - 2025: `{"alpha": 0.001340157400042114}`
- **elastic_net**
  - 2020: `{"alpha": 0.0005369929989034607, "l1_ratio": 0.5}`
  - 2021: `{"alpha": 5.870590616328627e-05, "l1_ratio": 0.95}`
  - 2022: `{"alpha": 0.0009014718067142274, "l1_ratio": 1.0}`
  - 2023: `{"alpha": 0.0009014718067142274, "l1_ratio": 1.0}`
  - 2024: `{"alpha": 0.0009014718067142274, "l1_ratio": 1.0}`
  - 2025: `{"alpha": 0.0009014718067142274, "l1_ratio": 1.0}`
- **random_forest**
  - 2020: `{"n_estimators": 300, "max_depth": 3, "colsample_bynode": 1.0, "min_child_weight": 50}`
  - 2021: `{"n_estimators": 800, "max_depth": 3, "colsample_bynode": 0.5, "min_child_weight": 20}`
  - 2022: `{"n_estimators": 800, "max_depth": 3, "colsample_bynode": 0.5, "min_child_weight": 20}`
  - 2023: `{"n_estimators": 800, "max_depth": 3, "colsample_bynode": 0.5, "min_child_weight": 20}`
  - 2024: `{"n_estimators": 800, "max_depth": 3, "colsample_bynode": 0.5, "min_child_weight": 20}`
  - 2025: `{"n_estimators": 800, "max_depth": 3, "colsample_bynode": 0.5, "min_child_weight": 20}`
- **xgboost**
  - 2020: `{"n_estimators": 300, "max_depth": 3, "learning_rate": 0.01, "min_child_weight": 5, "subsample": 0.7, "colsample_bytree": 1.0, "reg_lambda": 5.0}`
  - 2021: `{"n_estimators": 300, "max_depth": 3, "learning_rate": 0.01, "min_child_weight": 5, "subsample": 0.7, "colsample_bytree": 1.0, "reg_lambda": 5.0}`
  - 2022: `{"n_estimators": 300, "max_depth": 3, "learning_rate": 0.01, "min_child_weight": 5, "subsample": 0.7, "colsample_bytree": 1.0, "reg_lambda": 5.0}`
  - 2023: `{"n_estimators": 300, "max_depth": 3, "learning_rate": 0.01, "min_child_weight": 5, "subsample": 0.7, "colsample_bytree": 1.0, "reg_lambda": 5.0}`
  - 2024: `{"n_estimators": 300, "max_depth": 3, "learning_rate": 0.01, "min_child_weight": 5, "subsample": 0.7, "colsample_bytree": 1.0, "reg_lambda": 5.0}`
  - 2025: `{"n_estimators": 300, "max_depth": 3, "learning_rate": 0.01, "min_child_weight": 5, "subsample": 0.7, "colsample_bytree": 1.0, "reg_lambda": 5.0}`
- **lightgbm**
  - 2020: `{"n_estimators": 300, "num_leaves": 7, "max_depth": 7, "learning_rate": 0.01, "min_child_samples": 100, "feature_fraction": 0.85, "bagging_fraction": 0.85, "reg_lambda": 1.0}`
  - 2021: `{"n_estimators": 300, "num_leaves": 7, "max_depth": 7, "learning_rate": 0.01, "min_child_samples": 20, "feature_fraction": 0.85, "bagging_fraction": 1.0, "reg_lambda": 5.0}`
  - 2022: `{"n_estimators": 300, "num_leaves": 7, "max_depth": 7, "learning_rate": 0.01, "min_child_samples": 20, "feature_fraction": 0.85, "bagging_fraction": 1.0, "reg_lambda": 5.0}`
  - 2023: `{"n_estimators": 300, "num_leaves": 7, "max_depth": 7, "learning_rate": 0.01, "min_child_samples": 20, "feature_fraction": 0.85, "bagging_fraction": 1.0, "reg_lambda": 5.0}`
  - 2024: `{"n_estimators": 300, "num_leaves": 7, "max_depth": 7, "learning_rate": 0.01, "min_child_samples": 20, "feature_fraction": 0.85, "bagging_fraction": 1.0, "reg_lambda": 5.0}`
  - 2025: `{"n_estimators": 300, "num_leaves": 7, "max_depth": 7, "learning_rate": 0.01, "min_child_samples": 20, "feature_fraction": 0.85, "bagging_fraction": 1.0, "reg_lambda": 5.0}`

## Robustness: DM test with 10 Newey-West lags

| model | dm_stat | p_value |
|---|---|---|
| elastic_net | 0.604 | 0.546 |
| global_historical_mean | 1.070 | 0.285 |
| lasso | 0.552 | 0.581 |
| lightgbm | 1.481 | 0.139 |
| ols | 1.196 | 0.232 |
| random_forest | 1.753 | 0.080 |
| ridge | 0.056 | 0.955 |
| stock_specific_historical_mean | 1.810 | 0.070 |
| xgboost | 1.667 | 0.096 |
