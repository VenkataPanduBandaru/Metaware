"""Association statistics between eye-tracking features and BOLD networks."""
from __future__ import annotations

import numpy as np
import pandas as pd


def cosine_similarity_matrix(et_df: pd.DataFrame, bold_df: pd.DataFrame) -> pd.DataFrame:
    """Cosine similarity between every ET feature and every BOLD network time series.

    Rows where any ET value is NaN are dropped once before computing.

    Parameters
    ----------
    et_df : TRs x ET features.
    bold_df : TRs x networks (same index as ``et_df``).

    Returns
    -------
    DataFrame (ET features x networks) with values in [-1, 1].
    """
    combined = pd.concat([et_df, bold_df], axis=1).dropna(subset=et_df.columns)

    A = combined[et_df.columns].values.T    # (n_et, n_trs)
    B = combined[bold_df.columns].values.T  # (n_nets, n_trs)

    A_norm = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    B_norm = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    return pd.DataFrame(A_norm @ B_norm.T, index=et_df.columns, columns=bold_df.columns)


def ledoit_wolf_cov(X):
    """Ledoit-Wolf shrinkage covariance with a scaled-identity target.

    Uses ``sklearn.covariance.LedoitWolf`` when scikit-learn is installed, otherwise a numpy
    implementation of the same estimator. Returns ``(cov, shrinkage, backend)``.
    """
    X = np.asarray(X, dtype=float)
    try:
        from sklearn.covariance import LedoitWolf
        lw = LedoitWolf().fit(X)
        return lw.covariance_, float(lw.shrinkage_), "sklearn"
    except ImportError:
        pass
    n, p = X.shape
    Xc = X - X.mean(axis=0)
    S = Xc.T @ Xc / n
    mu = np.trace(S) / p
    d2 = np.sum((S - mu * np.eye(p)) ** 2) / p
    b2 = 0.0
    for i in range(n):
        xi = Xc[i][:, None]
        b2 += np.sum((xi @ xi.T - S) ** 2) / p
    b2 = min(b2 / n ** 2, d2)
    shrink = 0.0 if d2 == 0 else b2 / d2
    cov = shrink * mu * np.eye(p) + (1.0 - shrink) * S
    return cov, float(shrink), "numpy"


def partial_correlation_lw(df: pd.DataFrame, cols=None):
    """Regularised partial correlation matrix of ``df[cols]``.

    All-NaN and zero-variance columns are dropped and remaining NaNs are removed row-wise.
    The data are z-scored, a Ledoit-Wolf covariance is inverted to a precision matrix ``P`` and
    ``r_ij = -P_ij / sqrt(P_ii * P_jj)``.

    Returns
    -------
    (pcorr_df, info) where ``info`` has keys dropped, kept, shrinkage, backend, n_rows.
    """
    cols = list(df.columns if cols is None else cols)
    sub = df[cols].astype(float)
    dropped = {}
    for c in cols:
        s = sub[c]
        if s.isna().all():
            dropped[c] = "all-NaN"
        elif not np.isfinite(s.std(skipna=True)) or s.std(skipna=True) == 0:
            dropped[c] = "zero-variance"
    kept = [c for c in cols if c not in dropped]
    sub = sub[kept].dropna(axis=0, how="any")
    z = (sub - sub.mean()) / sub.std(ddof=0)
    cov, shrink, backend = ledoit_wolf_cov(z.values)
    prec = np.linalg.pinv(cov)
    prec = (prec + prec.T) / 2.0
    d = np.sqrt(np.diag(prec))
    pc = -prec / np.outer(d, d)
    np.fill_diagonal(pc, 1.0)
    pc = (pc + pc.T) / 2.0
    pc_df = pd.DataFrame(pc, index=kept, columns=kept)
    info = {"dropped": dropped, "kept": kept, "shrinkage": shrink,
            "backend": backend, "n_rows": int(len(sub))}
    return pc_df, info
