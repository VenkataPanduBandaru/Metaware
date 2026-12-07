"""Canonical haemodynamic response function and ET-feature convolution."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.stats import gamma as sp_gamma

log = logging.getLogger(__name__)


def canonical_hrf(tr: float = 1.0, oversampling: int = 10, time_length: float = 32.0) -> np.ndarray:
    """Double-gamma canonical HRF (SPM-style).

    Parameters
    ----------
    tr : repetition time in seconds.
    oversampling : temporal oversampling factor used to build the kernel before downsampling.
    time_length : length of the kernel in seconds.

    Returns
    -------
    HRF sampled at TR resolution, normalised so the peak is 1.
    """
    dt = tr / oversampling
    t = np.arange(0, time_length, dt)

    # Double-gamma parameters (SPM defaults)
    a1, b1 = 6.0, 1.0    # peak:       gamma(a1, b1)
    a2, b2 = 16.0, 1.0   # undershoot: gamma(a2, b2)
    c = 1.0 / 6.0        # undershoot ratio

    hrf_os = sp_gamma.pdf(t, a1, scale=b1) - c * sp_gamma.pdf(t, a2, scale=b2)
    hrf = hrf_os[::oversampling]  # downsample to TR resolution
    hrf /= hrf.max()
    return hrf


def convolve_et_with_hrf(et_tr_df: pd.DataFrame, tr: float = 1.0, skip_cols=None) -> pd.DataFrame:
    """Convolve each ET feature time series with the canonical HRF.

    NaNs are linearly interpolated before convolution and put back afterwards, so the output
    has the same valid/invalid pattern as the input. A column with fewer than 2 valid values is
    left unchanged.

    Parameters
    ----------
    et_tr_df : output of :func:`hcp_et_fmri.alignment.align_et_to_tr`.
    tr : TR in seconds (1.0 for HCP 7T movie data).
    skip_cols : columns to leave unchanged. Defaults to ``['valid_frac']``.

    Returns
    -------
    Same shape and column names as ``et_tr_df``.
    """
    if skip_cols is None:
        skip_cols = ["valid_frac"]

    hrf = canonical_hrf(tr=tr)
    result = et_tr_df.copy()
    feature_cols = [c for c in et_tr_df.columns if c not in skip_cols]

    for col in feature_cols:
        series = et_tr_df[col].values.astype(float)
        nan_mask = np.isnan(series)

        if nan_mask.any():
            idx = np.arange(len(series))
            valid = ~nan_mask
            if valid.sum() < 2:
                continue  # not enough data to interpolate
            series = np.interp(idx, idx[valid], series[valid])

        convolved = np.convolve(series, hrf, mode="full")[:len(series)]
        convolved[nan_mask] = np.nan
        result[col] = convolved

    log.info("HRF convolution applied to %d ET columns (kernel %d TRs, peak lag ~%d TRs).",
             len(feature_cols), len(hrf), int(np.argmax(hrf)))
    return result
