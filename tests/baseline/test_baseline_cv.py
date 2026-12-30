import numpy as np

from hcp_et_fmri.baseline.cv import block_splits, inner_splits, subject_group_splits


def test_blocks_cover_every_row_once_and_are_contiguous():
    tr = np.arange(4, 921)
    tests = [te for _, te in block_splits(tr, 5, 32)]
    allp = np.concatenate(tests)
    assert sorted(allp) == list(range(len(tr)))
    for te in tests:
        assert (np.diff(te) == 1).all()


def test_purge_gap_and_no_overlap():
    tr = np.arange(0, 500)
    for a, b in block_splits(tr, 5, 32):
        assert not set(a) & set(b)
        lo, hi = tr[b].min(), tr[b].max()
        assert (lo - tr[a][tr[a] < lo]).min() > 32 if (tr[a] < lo).any() else True
        assert (tr[a][tr[a] > hi] - hi).min() > 32 if (tr[a] > hi).any() else True


def test_inner_splits_only_use_given_rows():
    tr = np.arange(0, 500)
    a, _ = next(iter(block_splits(tr, 5, 32)))
    for itr, ite in inner_splits(tr[a], 4, 32):
        assert max(itr.max(), ite.max()) < len(a)


def test_subject_groups_cover_subjects_once():
    folds = list(subject_group_splits(11, 5))
    tests = np.concatenate([te for _, te in folds])
    assert sorted(tests) == list(range(11))
    assert all(not set(a) & set(b) for a, b in folds)

