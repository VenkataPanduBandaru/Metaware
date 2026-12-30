"""Ridge regression with train-only standardisation and per-network alpha selection."""
from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


class Standardizer:
    """z-scoring with statistics fitted on the training rows only; zero-variance columns map to 0."""

    def fit(self, X):
        X = np.asarray(X, float)
        self.mean_ = X.mean(axis=0)
        sd = X.std(axis=0)
        self.scale_ = np.where(sd > 1e-12, sd, 1.0)
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def fit_ridge_multi(X, Y, alphas):
    """Coefficients for every alpha: array (n_alpha, p, q). X and Y must be centred."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    lam, V = np.linalg.eigh(X.T @ X)
    lam = np.clip(lam, 0.0, None)
    VtXtY = V.T @ (X.T @ Y)
    return np.stack([V @ (VtXtY / (lam + a)[:, None]) for a in np.asarray(alphas, float)])


def select_alpha(X, Y, splits, alphas):
    """Per-target alpha (array (q,)) minimising the mean inner-fold squared error.

    ``splits`` are (train_pos, test_pos) pairs over the rows of X, so only rows passed in are used.
    Each inner fold standardises with its own training rows.
    """
    alphas = np.asarray(alphas, float)
    sse = np.zeros((len(alphas), np.asarray(Y).shape[1]))
    n = 0
    for tr, te in splits:
        xs, ys = Standardizer().fit(X[tr]), Standardizer().fit(Y[tr])
        coefs = fit_ridge_multi(xs.transform(X[tr]), ys.transform(Y[tr]), alphas)
        yte = ys.transform(Y[te])
        xte = xs.transform(X[te])
        for i in range(len(alphas)):
            sse[i] += ((yte - xte @ coefs[i]) ** 2).mean(axis=0)
        n += 1
    if n == 0:
        logger.warning("no inner splits; using the middle alpha")
        return np.full(np.asarray(Y).shape[1], alphas[len(alphas) // 2])
    best = sse.argmin(axis=0)
    if np.any(best == 0) or np.any(best == len(alphas) - 1):
        logger.warning("selected alpha at the edge of the grid for %d target(s)",
                       int(np.sum((best == 0) | (best == len(alphas) - 1))))
    return alphas[best]


def fit_predict(Xtr, Ytr, Xte, alpha_per_target):
    """Fit on the training rows and predict ``Xte``.

    Returns (prediction in the units of Y, coefficients (p, q) on standardised X and Y, training mean of Y).
    """
    alpha = np.asarray(alpha_per_target, float)
    xs, ys = Standardizer().fit(Xtr), Standardizer().fit(Ytr)
    uniq = np.unique(alpha)
    coefs = fit_ridge_multi(xs.transform(Xtr), ys.transform(Ytr), uniq)
    idx = np.searchsorted(uniq, alpha)
    coef = np.stack([coefs[idx[j], :, j] for j in range(len(alpha))], axis=1)
    pred = (xs.transform(Xte) @ coef) * ys.scale_ + ys.mean_
    return pred, coef, ys.mean_


def pearson_r(y, yhat):
    """Column-wise Pearson r; 0 where either column is constant."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    yc, pc = y - y.mean(axis=0), yhat - yhat.mean(axis=0)
    den = np.sqrt((yc ** 2).sum(axis=0) * (pc ** 2).sum(axis=0))
    return np.where(den > 1e-12, (yc * pc).sum(axis=0) / np.where(den > 1e-12, den, 1.0), 0.0)


def r2_score(y, yhat, baseline_mean):
    """1 - SSE / sum((y - baseline_mean)^2), baseline = training mean."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    den = ((y - baseline_mean) ** 2).sum(axis=0)
    return 1.0 - ((y - yhat) ** 2).sum(axis=0) / np.where(den > 1e-12, den, np.nan)
