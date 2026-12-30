import numpy as np
from baseline_helpers import make_subject

from hcp_et_fmri.baseline.data import ET_PREDICTORS, NETWORK_COLUMNS
from hcp_et_fmri.baseline.null import circular_shift, draw_offset


def test_shift_moves_all_et_columns_together_and_keeps_targets():
    df = make_subject(np.random.default_rng(0), 100)
    out = circular_shift(df, 17)
    for c in ET_PREDICTORS:
        np.testing.assert_array_equal(out[c].to_numpy(), np.roll(df[c].to_numpy(), 17))
    for c in NETWORK_COLUMNS:
        np.testing.assert_array_equal(out[c].to_numpy(), df[c].to_numpy())
    assert out["fix_dur_mean_ms"].isna().sum() == df["fix_dur_mean_ms"].isna().sum()
    assert out["fix_dur_mean_ms"].isna().to_numpy().tolist() == np.roll(df["fix_dur_mean_ms"].isna().to_numpy(), 17).tolist()
    assert sorted(out["pupil_mean"]) == sorted(df["pupil_mean"])


def test_offset_range_and_determinism():
    offs = [draw_offset(0, b, 123, 921, 60) for b in range(300)]
    assert min(offs) >= 60 and max(offs) <= 921 - 60
    assert offs == [draw_offset(0, b, 123, 921, 60) for b in range(300)]
    assert draw_offset(0, 1, 123, 921, 60) != draw_offset(1, 1, 123, 921, 60)
    # independent of which other subjects are drawn
    first = draw_offset(5, 2, 42, 921, 60)
    draw_offset(5, 2, 7, 921, 60)
    assert draw_offset(5, 2, 42, 921, 60) == first


