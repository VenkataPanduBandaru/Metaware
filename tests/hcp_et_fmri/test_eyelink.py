import numpy as np
import pandas as pd

from hcp_et_fmri.eyelink import et_process, isnum, parse_asc


def test_isnum():
    assert isnum("1.5") and isnum("-3") and isnum("nan")
    assert not isnum(".") and not isnum("abc") and not isnum(None)


def test_lost_eye_dot_becomes_nan_and_does_not_raise(asc_text):
    """Regression: EyeLink writes '.' for coordinates it lost; parsing used to crash on it."""
    samples, events, msgs = parse_asc(asc_text(n_trs=3).splitlines())
    sacc = events[events["type"] == "saccade"].reset_index(drop=True)
    assert len(sacc) == 2
    assert np.isnan(sacc.loc[0, "sx"]) and np.isnan(sacc.loc[0, "sy"])
    assert sacc.loc[0, "ex"] == 500.0 and sacc.loc[0, "peak_vel"] == 2.17  # 9th ESACC field (amplitude), see eyelink.py
    assert sacc.loc[1, "sx"] == 450.0


def test_event_message_and_sample_counts(asc_text):
    samples, events, msgs = parse_asc(asc_text(n_trs=3, hz=100).splitlines())
    assert (events["type"] == "fixation").sum() == 3
    assert (events["type"] == "blink").sum() == 1
    assert len(samples) == 3 * 100
    assert samples["time"].is_monotonic_increasing
    assert msgs["msg"].str.startswith("TRIALID").sum() == 3
    assert list(samples.columns) == ["time", "lx", "ly", "lp", "rx", "ry", "rp", "gx", "gy", "gp"]


def test_monocular_samples_fill_gaze_columns(asc_text):
    samples, _, _ = parse_asc(asc_text(n_trs=1).splitlines())
    assert (samples["gx"] == 500.0).all() and (samples["gp"] == 1000.0).all()
    assert samples["lx"].isna().all()


def test_binocular_composite_gaze_is_eye_mean(asc_text):
    samples, _, _ = parse_asc(asc_text(n_trs=1, binocular=True).splitlines())
    assert np.allclose(samples["gx"], 510.0) and np.allclose(samples["gy"], 305.0)
    assert np.allclose(samples["gp"], 1050.0)


def test_et_process_writes_csvs_and_accepts_str_dir(write_asc, tmp_path):
    asc = write_asc(n_trs=2)
    out = tmp_path / "et_out"
    samples, events, msgs = et_process(str(asc), str(out))
    for name in ("samples_clean.csv", "events_clean.csv", "messages.csv"):
        assert (out / name).is_file()
    assert len(pd.read_csv(out / "messages.csv")) == len(msgs)
