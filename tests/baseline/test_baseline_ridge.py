import logging

import numpy as np

from hcp_et_fmri.baseline.ridge import (Standardizer, fit_predict, fit_ridge_multi, pearson_r, r2_score,
                                        select_alpha)


def test_standardizer_uses_train_stats_and_zero_variance_safe():
    tr = np.array([[1.0, 5.0], [3.0, 5.0]])
    s = Standardizer().fit(tr)
    out = s.transform(np.array([[5.0, 5.0]]))
    np.testing.assert_allclose(out, [[3.0, 0.0]])


def test_recovers_planted_coefficients():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((500, 4))
    Y = (X @ np.array([[1.0], [0.0], [-2.0], [0.0]]) + 0.1 * rng.standard_normal((500, 1)))
    pred, coef, _ = fit_predict(X, Y, X, np.array([0.1]))
    assert pearson_r(Y, pred)[0] > 0.99
    ratio = coef[:, 0] / coef[0, 0]
    np.testing.assert_allclose(ratio, [1, 0, -2, 0], atol=0.05)
    assert r2_score(Y, pred, Y.mean(axis=0))[0] > 0.98


def test_test_rows_do_not_change_the_fit():
    rng = np.random.default_rng(1)
    X, Y = rng.standard_normal((100, 3)), rng.standard_normal((100, 2))
    _, c1, _ = fit_predict(X, Y, rng.standard_normal((10, 3)), np.array([1.0, 1.0]))
    _, c2, _ = fit_predict(X, Y, 100 + rng.standard_normal((10, 3)), np.array([1.0, 1.0]))
    np.testing.assert_array_equal(c1, c2)


def test_ridge_shrinks_with_alpha():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((100, 3)); X -= X.mean(0)
    Y = rng.standard_normal((100, 1)); Y -= Y.mean(0)
    c = fit_ridge_multi(X, Y, [0.1, 1000.0])
    assert np.linalg.norm(c[1]) < np.linalg.norm(c[0])


def test_select_alpha_uses_only_given_split_rows():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((200, 3))
    Y = X[:, :1] + rng.standard_normal((200, 1))
    Y[100:] = 1e6 * rng.standard_normal((100, 1))      # rows never referenced by the splits
    splits = [(np.arange(0, 60), np.arange(60, 100)), (np.arange(40, 100), np.arange(0, 40))]
    a = select_alpha(X, Y, splits, np.logspace(-1, 4, 11))
    assert a.shape == (1,) and a[0] <= 1000


def test_alpha_grid_edge_warns(caplog):
    rng = np.random.default_rng(4)
    X = rng.standard_normal((200, 3))
    Y = X[:, :1] * 5 + 0.01 * rng.standard_normal((200, 1))
    with caplog.at_level(logging.WARNING):
        select_alpha(X, Y, [(np.arange(100), np.arange(100, 200))], np.logspace(-1, 4, 11))
    assert "edge" in caplog.text


def test_constant_columns_give_zero_r():
    assert pearson_r(np.ones((5, 1)), np.arange(5.0)[:, None])[0] == 0.0

