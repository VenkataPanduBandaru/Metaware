"""Circular-shift null: move the ET table relative to the BOLD targets."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import NETWORK_COLUMNS


def draw_offset(seed: int, perm: int, subject_id, n: int, min_shift: int) -> int:
    """Offset in ``[min_shift, n - min_shift]``, reproducible per (seed, perm, subject), order independent."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(perm), int(subject_id)]))
    return int(rng.integers(min_shift, n - min_shift + 1))


def circular_shift(df: pd.DataFrame, offset: int, targets=NETWORK_COLUMNS) -> pd.DataFrame:
    """Roll every non-target column together by ``offset`` rows (NaN pattern moves with the data)."""
    out = df.copy()
    cols = [c for c in df.columns if c not in set(targets)]
    out[cols] = np.roll(df[cols].to_numpy(), int(offset), axis=0)
    return out
