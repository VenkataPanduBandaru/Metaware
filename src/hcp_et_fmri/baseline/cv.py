"""Blocked, purged and subject-grouped cross-validation splits (positions into arrays)."""
from __future__ import annotations

import numpy as np


def block_splits(tr_index, n_blocks: int, purge: int):
    """Yield ``(train_pos, test_pos)`` for contiguous blocks over the TR range.

    Training rows are farther than ``purge`` TRs from the test block on both sides. Blocks with no
    rows are skipped. ``tr_index`` may have gaps (it can be the training rows of an outer fold).
    """
    tr = np.asarray(tr_index)
    if len(tr) == 0:
        return
    edges = np.linspace(tr.min(), tr.max() + 1, n_blocks + 1)
    for k in range(n_blocks):
        lo, hi = edges[k], edges[k + 1]
        test = (tr >= lo) & (tr < hi)
        if not test.any():
            continue
        t_lo, t_hi = tr[test].min(), tr[test].max()
        train = (tr < t_lo - purge) | (tr > t_hi + purge)
        yield np.flatnonzero(train), np.flatnonzero(test)


inner_splits = block_splits


def subject_group_splits(n_subjects: int, n_groups: int):
    """Yield ``(train_subject_pos, test_subject_pos)`` with subjects dealt round-robin into groups."""
    n_groups = max(2, min(n_groups, n_subjects))
    groups = np.arange(n_subjects) % n_groups
    for g in range(n_groups):
        yield np.flatnonzero(groups != g), np.flatnonzero(groups == g)
