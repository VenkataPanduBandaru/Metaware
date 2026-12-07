import numpy as np
import pandas as pd
import pytest

from hcp_et_fmri.alignment import ALIGNED_COLUMNS, AlignmentError, align_et_to_tr, extract_tr_onsets
from hcp_et_fmri.eyelink import parse_asc


def test_extract_tr_onsets_one_per_trialid(asc_text):
    _, _, msgs = parse_asc(asc_text(n_trs=5).splitlines())
    onsets = extract_tr_onsets(msgs)
    assert list(onsets) == [1000.0, 2000.0, 3000.0, 4000.0, 5000.0]


def test_extract_tr_onsets_orders_by_tr_number():
    msgs = pd.DataFrame({"time": [3000, 1000, 2000], "msg": ["TRIALID 3", "TRIALID 1", "TRIALID 2"]})
    assert list(extract_tr_onsets(msgs)) == [1000.0, 2000.0, 3000.0]


def test_extract_tr_onsets_empty_inputs():
    assert len(extract_tr_onsets(pd.DataFrame())) == 0
    assert len(extract_tr_onsets(pd.DataFrame({"time": [1], "msg": ["!MODE RECORD"]}))) == 0


def test_align_returns_one_row_per_tr(asc_text, write_summary):
    """Regression for the 1-row bug: every TRIALID gives a row."""
    samples, events, msgs = parse_asc(asc_text(n_trs=5).splitlines())
    out = align_et_to_tr(samples, events, write_summary(n_trs=5), msgs_df=msgs)
    assert len(out) == 5
    assert list(out.columns) == ALIGNED_COLUMNS
    assert list(out.index) == [0, 1, 2, 3, 4]
    assert (out["fix_count"] == 1).all()
    assert out["blink_count"].tolist() == [1, 0, 0, 0, 0]
    assert out["sacc_count"].tolist() == [1, 1, 0, 0, 0]
    assert np.allclose(out["valid_frac"], 1.0) and np.allclose(out["gaze_x_mean"], 500.0)


def test_only_one_trialid_fails_loudly(asc_text, write_summary):
    """HCP subjects such as 126426 have only 'TRIALID 1': one onset cannot define TR windows."""
    samples, events, msgs = parse_asc(asc_text(n_trs=5, trialid_for_every_tr=False).splitlines())
    assert len(extract_tr_onsets(msgs)) == 1
    with pytest.raises(AlignmentError, match="found 1 TR onset"):
        align_et_to_tr(samples, events, write_summary(n_trs=5, tr_count=1), msgs_df=msgs)


def test_no_trialid_at_all_fails_loudly(asc_text, write_summary):
    samples, events, _ = parse_asc(asc_text(n_trs=2).splitlines())
    msgs = pd.DataFrame({"time": [1], "msg": ["!MODE RECORD"]})
    with pytest.raises(AlignmentError):
        align_et_to_tr(samples, events, write_summary(n_trs=2), msgs_df=msgs)


def test_alignment_error_is_a_value_error():
    assert issubclass(AlignmentError, ValueError)


def test_summary_fallback_without_messages(asc_text, write_summary):
    samples, events, _ = parse_asc(asc_text(n_trs=3).splitlines())
    out = align_et_to_tr(samples, events, write_summary(n_trs=3))
    assert len(out) == 3
