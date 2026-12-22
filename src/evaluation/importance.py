"""Stage 1 feature importance on outer-test data (protocol section 11).

Usage:  python -m src.evaluation.importance [--run-name v1_main] [--repeats 5]

For every fitted model, each outer fold's selected model is refit on that fold's training
data (same rows and parameters as M4) and scored on its outer-test year.

* Permutation importance, single features and whole families:
    - stock-level features are shuffled across stocks WITHIN each date (the time
      structure and each day's distribution stay intact);
    - market-context features are identical for all stocks on a date, so whole dates
      are shuffled instead (every stock on date t gets the market values of another date).
  Importance = MSE increase and Rank IC decrease versus the unpermuted predictions.
* TreeSHAP (mean |contribution|) for the tree ensembles, from xgboost / lightgbm.
* Standardized coefficients for the linear models.

Importance is measured after the model comparison and is not used to revise it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.evaluation.metrics import daily_rank_ic
from src.models.candidates import make_estimator
from src.models.run import Data, log

ROOT = Path(__file__).resolve().parents[2]
TREES = ["random_forest", "xgboost", "lightgbm"]


# ---------- permutation ----------
def within_date_permutation(groups: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Row order that shuffles rows only among rows of the same date."""
    order = np.empty(sum(len(g) for g in groups), dtype=int)
    for g in groups:
        order[g] = rng.permutation(g)
    return order


def across_date_permutation(date_codes: np.ndarray, first_row: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Row order that gives every row the values of one row from a randomly reassigned date."""
    mapping = rng.permutation(len(first_row))          # date d takes the values of date mapping[d]
    return first_row[mapping[date_codes]]


def permuted(X: np.ndarray, cols: list[int], order: np.ndarray) -> np.ndarray:
    Xp = X.copy()
    Xp[:, cols] = X[order][:, cols]
    return Xp


def score(date: pd.Series, y: np.ndarray, yhat: np.ndarray) -> tuple[float, float]:
    return float(np.mean((y - yhat) ** 2)), float(daily_rank_ic(date, y, yhat).mean())


# ---------- refit selected models ----------
def fitted_models(model: str, mcfg: dict, data: Data, selected: pd.DataFrame, seed: int) -> dict:
    out = {}
    for f in data.folds:
        params = json.loads(selected[(selected["model"] == model) &
                                     (selected["outer_test_year"] == f.test_year)]["params"].iloc[0])
        tr = data.rows(f.outer.train_dates)
        est = make_estimator(model, mcfg, params, len(tr), seed)
        out[f.test_year] = est.fit(data.X[tr], data.y[tr])
    return out


def tree_shap(model: str, est, X: np.ndarray) -> np.ndarray:
    """Mean |SHAP| per feature (bias column dropped)."""
    if model == "lightgbm":
        contrib = est.predict(X, pred_contrib=True)
    else:
        import xgboost as xgb
        contrib = est.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    return np.abs(contrib[:, :-1]).mean(axis=0)


def linear_coefs(est) -> np.ndarray:
    return est[-1].coef_ if hasattr(est, "__getitem__") else est.coef_


def run_model(model: str, mcfg: dict, data: Data, selected: pd.DataFrame, features: list[str],
              families: dict[str, str], repeats: int, seed: int) -> tuple[pd.DataFrame, np.ndarray | None]:
    models = fitted_models(model, mcfg, data, selected, seed)
    test = np.concatenate([data.year_rows(Y) for Y in models])
    date = data.date.iloc[test].reset_index(drop=True)
    X, y = data.X[test], data.y[test]
    year = data.year[test]

    def predict(Xin: np.ndarray) -> np.ndarray:
        out = np.empty(len(Xin))
        for Y, est in models.items():
            m = year == Y
            out[m] = est.predict(Xin[m])
        return out

    base_mse, base_ic = score(date, y, predict(X))
    codes, uniques = pd.factorize(date)
    groups = [np.flatnonzero(codes == c) for c in range(len(uniques))]
    first_row = np.array([g[0] for g in groups])
    market = {f for f, fam in families.items() if fam == "market_context"}

    targets = [(f, "feature", [features.index(f)], f in market) for f in features]
    for fam in dict.fromkeys(families.values()):
        cols = [features.index(f) for f in features if families[f] == fam]
        targets.append((fam, "family", cols, fam == "market_context"))

    rows = []
    rng = np.random.default_rng(seed)
    for name, level, cols, is_market in targets:
        d_mse, d_ic = [], []
        for _ in range(repeats):
            order = across_date_permutation(codes, first_row, rng) if is_market else within_date_permutation(groups, rng)
            mse, ic = score(date, y, predict(permuted(X, cols, order)))
            d_mse.append(mse - base_mse)
            d_ic.append(base_ic - ic)
        rows.append({"model": model, "level": level, "name": name,
                     "family": families.get(name, name), "base_mse": base_mse, "base_rank_ic": base_ic,
                     "mse_increase": np.mean(d_mse), "mse_increase_sd": np.std(d_mse),
                     "rank_ic_drop": np.mean(d_ic), "rank_ic_drop_sd": np.std(d_ic)})

    extra = None
    if model in TREES:
        extra = np.mean([tree_shap(model, est, data.X[data.year_rows(Y)]) for Y, est in models.items()], axis=0)
    else:
        extra = np.mean([linear_coefs(est) for est in models.values()], axis=0)
    return pd.DataFrame(rows), extra


# ---------- report ----------
def md_table(df: pd.DataFrame, fmt: str) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join([df.index.name or ""] + [str(c) for c in cols]) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, r in df.iterrows():
        out.append("| " + " | ".join([str(idx)] + ["–" if pd.isna(v) else fmt.format(v) for v in r]) + " |")
    return "\n".join(out)


def write_report(perm: pd.DataFrame, shap: pd.DataFrame, coefs: pd.DataFrame, families: dict, repeats: int) -> Path:
    fam = perm[perm["level"] == "family"]
    ic_fam = fam.pivot(index="name", columns="model", values="rank_ic_drop").rename_axis("family")
    mse_fam = (fam.pivot(index="name", columns="model", values="mse_increase") * 1e6).rename_axis("family")
    base = perm.groupby("model")[["base_mse", "base_rank_ic"]].first()
    base["base_mse"] *= 1e4
    base = base.rename(columns={"base_mse": "MSE ×1e4", "base_rank_ic": "Rank IC"})

    feat = perm[perm["level"] == "feature"]
    top_ic = feat.groupby("name")["rank_ic_drop"].mean().sort_values(ascending=False)
    top = pd.DataFrame({"family": [families[n] for n in top_ic.index], "Rank IC drop": top_ic.values},
                       index=pd.Index(top_ic.index, name="feature")).head(10)
    top_text = "\n".join(["| feature | family | mean Rank IC drop |", "|---|---|---|"] +
                          [f"| {n} | {r['family']} | {r['Rank IC drop']:+.4f} |" for n, r in top.iterrows()])

    shap_share = shap.div(shap.sum(axis=0), axis=1)
    shap_fam = shap_share.groupby(shap_share.index.map(families)).sum().rename_axis("family")
    shap_top = shap_share.mean(axis=1).sort_values(ascending=False).head(10).to_frame("mean share").rename_axis("feature")

    text = f"""# Stage 1 feature importance

Measured on the outer-test years 2020–2025 with each fold's selected model refit on its own training
data (protocol section 11). Generated by `src/evaluation/importance.py`.

**Read with caution.** No model beats the zero predictor, and Rank IC is not significant (see
[`v1_results.md`](v1_results.md)). These numbers describe **what the models rely on**, not proven
predictive signal. Correlated features can substitute for each other, so single-feature numbers are
unstable; the family-level results are more reliable.

**Method.** Stock-level features are shuffled across stocks within each date. Market-context features,
which are identical for all stocks on a date, are shuffled across dates. Each permutation is repeated
{repeats} times. A positive Rank IC drop or MSE increase means the model used that information.

## Unpermuted outer-test performance

{md_table(base, '{:.4f}')}

## Rank IC drop when a whole family is permuted

{md_table(ic_fam, '{:+.4f}')}

## MSE increase (×1e6) when a whole family is permuted

{md_table(mse_fam, '{:+.3f}')}

## Top 10 single features by mean Rank IC drop (all models)

{top_text}

## TreeSHAP: share of mean |contribution| by family

{md_table(shap_fam, '{:.1%}')}

Top 10 features by mean SHAP share across the tree models:

{md_table(shap_top, '{:.1%}')}

## Linear models: mean standardized coefficients (×1e4)

{md_table(coefs * 1e4, '{:+.2f}')}

A negative coefficient on a recent-return feature means the model bets on short-term reversal.
"""
    out = ROOT / "reports" / "v1_feature_importance.md"
    out.write_text(text)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="v1_main")
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()

    mcfg = yaml.safe_load(open(ROOT / "configs" / "model_config.yaml"))
    fcfg = yaml.safe_load(open(ROOT / "configs" / "feature_config.yaml"))
    features = list(fcfg["features"])
    families = {f: spec["family"] for f, spec in fcfg["features"].items()}
    seed = mcfg["hyperparameter_tuning"]["search_seed"]
    data = Data(pd.read_parquet(ROOT / "data" / "processed" / "panel.parquet"), features,
                fcfg["target"]["name"], mcfg)
    run = ROOT / "experiments" / args.run_name
    selected = pd.read_csv(run / "selected_params.csv")
    out_dir = run / "importance"
    out_dir.mkdir(exist_ok=True)

    perms, shap, coefs = [], {}, {}
    for model in [m for m, c in mcfg["models"].items() if c.get("enabled")]:
        log(f"{model}: refit selected models and permute")
        perm, extra = run_model(model, mcfg["models"][model], data, selected, features, families,
                                args.repeats, seed)
        perms.append(perm)
        (shap if model in TREES else coefs)[model] = extra
    perm = pd.concat(perms, ignore_index=True)
    shap = pd.DataFrame(shap, index=pd.Index(features, name="feature"))
    coefs = pd.DataFrame(coefs, index=pd.Index(features, name="feature"))
    perm.to_csv(out_dir / "permutation.csv", index=False)
    shap.to_csv(out_dir / "tree_shap.csv")
    coefs.to_csv(out_dir / "linear_coefficients.csv")
    path = write_report(perm, shap, coefs, families, args.repeats)
    log(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
