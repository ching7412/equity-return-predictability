"""Write reports/v1_results.md from experiments/<run_name>/ outputs.

Usage:  python -m src.evaluation.report [--run-name v1_main]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.evaluation.metrics import daily_rank_ic, newey_west_var

ROOT = Path(__file__).resolve().parents[2]
ORDER = ["zero_predictor", "global_historical_mean", "stock_specific_historical_mean",
         "ols", "ridge", "lasso", "elastic_net", "random_forest", "xgboost", "lightgbm"]


def md(df: pd.DataFrame, fmt: str = "{:.4f}") -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        cells = ["–" if pd.isna(v) else (fmt.format(v) if isinstance(v, (float, np.floating)) else str(v))
                 for v in row]
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


def ic_tstats(preds: pd.DataFrame, lags: int) -> pd.Series:
    out = {}
    for model, g in preds.groupby("model"):
        ic = daily_rank_ic(g["date"], g["y"], g["yhat"]).dropna()
        out[model] = ic.mean() / np.sqrt(newey_west_var(ic.to_numpy(), lags) / len(ic)) if len(ic) else np.nan
    return pd.Series(out)


LABELS = {"zero_predictor": "Zero predictor", "global_historical_mean": "Global historical mean",
          "stock_specific_historical_mean": "Stock historical mean", "ols": "OLS", "ridge": "Ridge",
          "lasso": "Lasso", "elastic_net": "ElasticNet", "random_forest": "Random Forest",
          "xgboost": "XGBoost", "lightgbm": "LightGBM"}


def readme_table(table: pd.DataFrame) -> None:
    """Replace the block between the RESULTS_TABLE markers in README.md."""
    t = table[["R²_OOS", "Rank IC", "IC t (NW)", "DM p"]].copy()
    rows = ["| Model | R²_OOS | Rank IC | IC t | DM p |", "|---|---:|---:|---:|---:|"]
    for m, r in t.iterrows():
        f = lambda v, s: "–" if pd.isna(v) else s.format(v)
        rows.append(f"| {LABELS.get(m, m)} | {f(r['R²_OOS'], '{:+.2%}')} | {f(r['Rank IC'], '{:.4f}')} | "
                    f"{f(r['IC t (NW)'], '{:.2f}')} | {f(r['DM p'], '{:.2f}')} |")
    readme = ROOT / "README.md"
    text = readme.read_text()
    start, end = "<!-- RESULTS_TABLE -->", "<!-- /RESULTS_TABLE -->"
    if start in text and end in text:
        head, rest = text.split(start, 1)
        _, tail = rest.split(end, 1)
        readme.write_text(head + start + "\n" + "\n".join(rows) + "\n" + end + tail)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="v1_main")
    run = ROOT / "experiments" / ap.parse_args().run_name
    metrics = pd.read_csv(run / "metrics.csv")
    dm = pd.read_csv(run / "dm_tests.csv")
    preds = pd.read_parquet(run / "predictions.parquet")
    manifest = yaml.safe_load(open(run / "manifest.yaml"))
    models = [m for m in ORDER if m in set(metrics["model"])]
    main_lag = int(dm["nw_lags"].min())

    pooled = metrics[metrics["year"] == "pooled"].set_index("model").loc[models]
    pooled["rank_ic_t_nw"] = ic_tstats(preds, main_lag)
    dm_main = dm[dm["nw_lags"] == main_lag].set_index("model")
    pooled["dm_vs_zero"] = dm_main["dm_stat"]
    pooled["dm_p"] = dm_main["p_value"]
    table = pooled[["mse", "r2_oos", "mae", "mean_rank_ic", "rank_ic_ir", "rank_ic_t_nw", "dm_vs_zero", "dm_p"]]
    table = table.rename_axis("model")
    table["mse"] *= 1e4
    table["mae"] *= 1e2
    table = table.rename(columns={"mse": "MSE ×1e4", "mae": "MAE ×1e2", "r2_oos": "R²_OOS",
                                  "mean_rank_ic": "Rank IC", "rank_ic_ir": "IC IR",
                                  "rank_ic_t_nw": "IC t (NW)", "dm_vs_zero": "DM vs zero", "dm_p": "DM p"})

    yearly = metrics[metrics["year"] != "pooled"].copy()
    yearly["year"] = yearly["year"].astype(int)
    r2 = yearly.pivot(index="model", columns="year", values="r2_oos").loc[models].rename_axis("model")
    ic = yearly.pivot(index="model", columns="year", values="mean_rank_ic").loc[models].rename_axis("model")

    sel_path = run / "selected_params.csv"
    sel_lines = []
    if sel_path.exists():
        sel = pd.read_csv(sel_path)
        for m in [m for m in models if m in set(sel["model"])]:
            g = sel[sel["model"] == m]
            if g["params"].iloc[0] == "{}":
                continue
            sel_lines.append(f"- **{m}**")
            for _, r in g.iterrows():
                sel_lines.append(f"  - {r['outer_test_year']}: `{json.dumps(json.loads(r['params']))}`")

    best_r2 = table["R²_OOS"].drop("zero_predictor").idxmax()
    text = f"""# V1 results: prediction benchmark

Generated from `experiments/{run.name}/` (git `{manifest.get('git_commit')}`). Outer test years 2020–2025,
{manifest['rows']:,} stock-date rows ({manifest['rows_dropped_missing_features']} dropped for missing features).
Protocol: [`docs/experimental_protocol.md`](../docs/experimental_protocol.md).

Target: 5-day close-to-close return minus SPY. R²_OOS is measured against predicting zero (protocol 10.2).
Rank IC is the mean daily Spearman correlation; IC IR is not annualized. IC t and the DM test use
Newey-West standard errors with {main_lag} lags (overlapping 5-day targets); DM < 0 means lower loss than zero.

## Pooled outer-test results (2020–2025)

{md(table)}

Best R²_OOS other than the zero predictor: **{best_r2}** ({table.loc[best_r2, 'R²_OOS']:.4%}).

## R²_OOS by outer test year

{md(r2)}

## Mean Rank IC by outer test year

{md(ic)}

## Selected hyperparameters by outer fold

{chr(10).join(sel_lines)}

## Robustness: DM test with {int(dm['nw_lags'].max())} Newey-West lags

{md(dm[dm['nw_lags'] == dm['nw_lags'].max()].set_index('model')[['dm_stat', 'p_value']].rename_axis('model'), '{:.3f}')}
"""
    readme_table(table)
    out = ROOT / "reports" / "v1_results.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(text)
    print(f"wrote {out.relative_to(ROOT)}")
    print(md(table))


if __name__ == "__main__":
    main()
