"""Merge TR-aligned eye-tracking features with BOLD network time series."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .hrf import convolve_et_with_hrf


def build_et_bold_aligned(et_tr_df: pd.DataFrame, net_df: pd.DataFrame, tr: float = 1.0) -> pd.DataFrame:
    """Combine HRF-convolved ET features with BOLD network time series, plus two derived columns.

    Parameters
    ----------
    et_tr_df : output of :func:`hcp_et_fmri.alignment.align_et_to_tr` (TRs x features).
    net_df : networks x TRs (``network_timeseries.csv`` read with ``index_col=0``).
    tr : TR in seconds for the HRF.

    Returns
    -------
    DataFrame indexed by ``TR`` with the ET features (without ``tr_onset_ms``), one column per
    network, and:

    * ``blink_frequency``: rolling mean of ``blink_count`` over 10 TRs.
    * ``pupil_mean_blink_weighted``: ``pupil_mean`` times +1 where the z-scored
      ``blink_frequency`` is >= 0 and -1 otherwise.

    Only the first ``min(n_ET_TRs, n_BOLD_TRs)`` rows are kept.
    """
    et_tr_hrf = convolve_et_with_hrf(et_tr_df, tr=tr)

    bold_tr_df = net_df.T.reset_index(drop=True)
    bold_tr_df.index.name = "TR"

    n_common = min(len(et_tr_hrf), len(bold_tr_df))
    et_feat = et_tr_hrf.drop(columns=["tr_onset_ms"], errors="ignore")
    et_aligned = et_feat.iloc[:n_common].reset_index(drop=True)
    bold_aligned = bold_tr_df.iloc[:n_common].reset_index(drop=True)

    combined_df = pd.concat([et_aligned, bold_aligned], axis=1)
    combined_df.index.name = "TR"

    combined_df["blink_frequency"] = combined_df["blink_count"].rolling(10, min_periods=1).mean()

    bf = combined_df["blink_frequency"]
    bf_z = (bf - bf.mean()) / (bf.std() + 1e-9)
    combined_df["pupil_mean_blink_weighted"] = combined_df["pupil_mean"] * np.where(bf_z >= 0, 1.0, -1.0)
    return combined_df
