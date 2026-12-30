"""Permutation p-values, max-statistic FWER and Benjamini-Hochberg FDR."""
from __future__ import annotations

import numpy as np


def p_value(observed, null):
    """One-sided p = (1 + #{null >= obs}) / (1 + B); null has shape (B, ...) matching observed."""
    null = np.asarray(null, float)
    return (1.0 + (null >= np.asarray(observed, float)).sum(axis=0)) / (1.0 + null.shape[0])


def max_stat_fwer(observed, null):
    """FWER p over targets: each target is standardised by its own null mean/sd, max taken per permutation."""
    null, observed = np.asarray(null, float), np.asarray(observed, float)
    mu, sd = null.mean(axis=0), null.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    max_null = ((null - mu) / sd).max(axis=1)
    z_obs = (observed - mu) / sd
    return (1.0 + (max_null[:, None] >= z_obs[None, :]).sum(axis=0)) / (1.0 + null.shape[0])


def bh_fdr(p):
    """Benjamini-Hochberg q-values."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    q = p[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return out
