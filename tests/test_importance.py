"""Feature-importance tests: permutation schemes respect the date structure."""
import numpy as np
import pandas as pd

from src.evaluation.importance import across_date_permutation, permuted, score, within_date_permutation


def toy(n_dates=50, n_stocks=10, seed=0):
    rng = np.random.default_rng(seed)
    date = pd.Series(np.repeat(pd.bdate_range("2020-01-01", periods=n_dates), n_stocks))
    codes, uniques = pd.factorize(date)
    groups = [np.flatnonzero(codes == c) for c in range(len(uniques))]
    market = np.repeat(rng.normal(size=n_dates), n_stocks)              # same for all stocks on a date
    signal = rng.normal(size=len(date))
    noise = rng.normal(size=len(date))
    X = np.column_stack([signal, noise, market])
    return date, codes, groups, X, rng


def test_within_date_permutation_keeps_each_date_distribution():
    date, codes, groups, X, rng = toy()
    order = within_date_permutation(groups, rng)
    assert (codes[order] == codes).all()                                 # rows only move within their date
    Xp = permuted(X, [0], order)
    for g in groups:
        assert sorted(Xp[g, 0]) == sorted(X[g, 0])
    assert not np.allclose(Xp[:, 0], X[:, 0])
    assert np.array_equal(Xp[:, 1:], X[:, 1:])                           # other columns untouched


def test_across_date_permutation_keeps_market_features_constant_within_date():
    date, codes, groups, X, rng = toy()
    first_row = np.array([g[0] for g in groups])
    Xp = permuted(X, [2], across_date_permutation(codes, first_row, rng))
    for g in groups:
        assert np.unique(Xp[g, 2]).size == 1                             # still one value per date
    assert sorted(np.unique(Xp[:, 2])) == sorted(np.unique(X[:, 2]))     # same set of daily values
    assert not np.allclose(Xp[:, 2], X[:, 2])


def test_permuting_a_used_feature_hurts_and_noise_does_not():
    date, codes, groups, X, rng = toy(n_dates=200)
    y = X[:, 0] + 0.1 * rng.normal(size=len(X))
    predict = lambda Z: Z[:, 0]                                          # model uses feature 0 only
    base_mse, base_ic = score(date, y, predict(X))
    mse_sig, ic_sig = score(date, y, predict(permuted(X, [0], within_date_permutation(groups, rng))))
    mse_noise, ic_noise = score(date, y, predict(permuted(X, [1], within_date_permutation(groups, rng))))
    assert mse_sig > base_mse * 5 and base_ic - ic_sig > 0.5
    assert mse_noise == base_mse and ic_noise == base_ic


def test_permutation_is_reproducible():
    _, _, groups, _, _ = toy()
    a = within_date_permutation(groups, np.random.default_rng(42))
    b = within_date_permutation(groups, np.random.default_rng(42))
    assert np.array_equal(a, b)
