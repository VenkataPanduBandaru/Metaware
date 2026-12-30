"""Lagged design matrix. Input ET columns are already HRF-convolved: nothing is convolved here."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import ET_PREDICTORS, NETWORK_COLUMNS

BLINK_WINDOW = 10


@dataclass
class Design:
    X: np.ndarray            # (n_rows, n_metrics * n_lags), NaN where unusable
    Y: np.ndarray            # (n_rows, n_targets)
    tr_index: np.ndarray     # TR position of each row
    valid: np.ndarray        # bool, all predictors and targets finite
    columns: list[str]       # "<metric>@lag<L>", metric-major
    metrics: list[str]
    lags: tuple[int, ...]
    targets: list[str]
    n_total: int             # rows in the input table
    blink_freq: np.ndarray | None = None  # lag-0 blink_frequency per row (derived option)

    @property
    def n_valid(self) -> int:
        return int(self.valid.sum())

    @property
    def n_dropped(self) -> int:
        return self.n_total - self.n_valid


def derive_blink_features(df: pd.DataFrame, train_mean: float | None = None,
                          train_std: float | None = None) -> pd.DataFrame:
    """Recompute ``blink_frequency`` and ``pupil_mean_blink_weighted``.

    blink_frequency is a trailing rolling mean of blink_count (row local). The sign of the weighted
    pupil uses ``(blink_frequency - train_mean) / train_std``; when the statistics are None they come
    from the whole table, which must not be used inside cross-validation.
    """
    bf = df["blink_count"].rolling(BLINK_WINDOW, min_periods=1).mean()
    mean = float(np.nanmean(bf)) if train_mean is None else float(train_mean)
    std = float(np.nanstd(bf)) if train_std is None else float(train_std)
    z = (bf - mean) / std if std > 0 else bf * 0.0
    return pd.DataFrame({"blink_frequency": bf, "pupil_mean_blink_weighted": df["pupil_mean"] * np.sign(z)},
                        index=df.index)


def _lag(v: np.ndarray, lag: int) -> np.ndarray:
    """Value of ``v`` at t - lag (NaN where undefined)."""
    out = np.full(v.shape, np.nan)
    if lag == 0:
        out[:] = v
    elif lag > 0:
        out[lag:] = v[:-lag]
    else:
        out[:lag] = v[-lag:]
    return out


def build_design(df: pd.DataFrame, lags=(0, 2, 4), include_derived: bool = False,
                 derive_threshold: tuple[float, float] | None = None,
                 extra_columns=(), targets=NETWORK_COLUMNS) -> Design:
    """Build the lagged design. Rows ``t < max(lags)`` are dropped; rows with any NaN are flagged invalid.

    ``extra_columns`` appends further table columns as predictors (seam for a second model; unused by the CLI).
    """
    lags = tuple(int(x) for x in lags)
    metrics = list(ET_PREDICTORS)
    work = df
    blink_freq = None
    if include_derived:
        derived = derive_blink_features(df, *(derive_threshold or (None, None)))
        work = pd.concat([df, derived], axis=1)
        metrics += list(derived.columns)
        blink_freq = derived["blink_frequency"].to_numpy(float)
    metrics += [c for c in extra_columns if c not in metrics]
    cols, names = [], []
    for m in metrics:
        v = work[m].to_numpy(float)
        for L in lags:
            cols.append(_lag(v, L))
            names.append(f"{m}@lag{L}")
    start = max(0, max(lags))
    X = np.column_stack(cols)[start:]
    Y = df[list(targets)].to_numpy(float)[start:]
    valid = np.isfinite(X).all(axis=1) & np.isfinite(Y).all(axis=1)
    return Design(X=X, Y=Y, tr_index=np.arange(start, len(df)), valid=valid, columns=names,
                  metrics=metrics, lags=lags, targets=list(targets), n_total=len(df),
                  blink_freq=None if blink_freq is None else blink_freq[start:])
