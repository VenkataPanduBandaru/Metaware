"""Synthetic-data helpers with a planted ET -> BOLD relation. No HCP files are read."""
import numpy as np
import pandas as pd

from hcp_et_fmri.baseline.data import DERIVED_COLUMNS, ET_PREDICTORS, NETWORK_COLUMNS, QC_COLUMNS

PLANTED = {"Auditory": ("pupil_mean", 1.0), "Default Mode": ("gaze_x_mean", -0.9),
           "Primary Visual": ("blink_count", 0.8)}
PLANTED_LAG = 2


def ar1(rng, n, phi):
    e = rng.standard_normal(n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x / x.std()


def make_subject(rng, n=400, plant=True, nan_rows=6):
    et = {c: ar1(rng, n, 0.9) + (10 if c.startswith("pupil") else 0) for c in ET_PREDICTORS}
    df = pd.DataFrame(et)
    df.index.name = "TR"
    for net in NETWORK_COLUMNS:
        y = 1e4 + 50 * ar1(rng, n, 0.8)
        if plant and net in PLANTED:
            col, w = PLANTED[net]
            z = (df[col] - df[col].mean()) / df[col].std()
            y = y + 50 * w * z.shift(PLANTED_LAG).fillna(0).to_numpy()
        df[net] = y
    df[QC_COLUMNS[0]] = 1.0
    df["blink_frequency"] = df["blink_count"].rolling(10, min_periods=1).mean()
    df["pupil_mean_blink_weighted"] = df["pupil_mean"]
    if nan_rows:
        df.loc[rng.choice(np.arange(10, n), nan_rows, replace=False), "fix_dur_mean_ms"] = np.nan
    return df


def make_subjects(n_sub=8, n=400, seed=1, plant=True):
    rng = np.random.default_rng(seed)
    return {str(100000 + i): make_subject(rng, n, plant) for i in range(n_sub)}


def make_manifest(coverages, bad_ids=()):
    out = {}
    for i, cov in enumerate(coverages):
        sid = str(100000 + i)
        out[sid] = {"status": "done", "et_coverage": cov, "aligned_shape": [921, 27], "bold_trs": 921}
    for sid in bad_ids:
        out[sid] = {"status": "done", "et_coverage": 1.0, "aligned_shape": [921, 27], "bold_trs": 921}
    return out




