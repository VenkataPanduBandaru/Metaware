import numpy as np
from baseline_helpers import make_subject

from hcp_et_fmri.baseline.data import DERIVED_COLUMNS, ET_PREDICTORS
from hcp_et_fmri.baseline.features import build_design, derive_blink_features


def df():
    return make_subject(np.random.default_rng(0), 100, nan_rows=0)


def test_lag_columns_equal_shifted_et():
    d = df()
    des = build_design(d, lags=(0, 2, 4))
    j = des.columns.index("pupil_mean@lag2")
    t = des.tr_index
    np.testing.assert_allclose(des.X[:, j], d["pupil_mean"].to_numpy()[t - 2])
    assert des.tr_index[0] == 4 and len(des.X) == 96 and des.X.shape[1] == 33


def test_nan_row_dropped_not_imputed():
    d = df()
    d.loc[50, "fix_dur_mean_ms"] = np.nan
    des = build_design(d, lags=(0, 2, 4))
    bad = des.tr_index[~des.valid]
    assert set(bad) == {50, 52, 54}
    assert des.n_valid == 93 and des.n_dropped == 7
    assert np.isnan(des.X[~des.valid]).any(axis=1).all()


def test_default_predictors_exclude_qc_and_derived():
    des = build_design(df())
    assert des.metrics == list(ET_PREDICTORS)
    assert not any(c.split("@")[0] in (*DERIVED_COLUMNS, "valid_frac") for c in des.columns)


def test_derived_sign_threshold_uses_given_train_stats_only():
    d = df()
    hi = derive_blink_features(d, 1e9, 1.0)["pupil_mean_blink_weighted"]
    lo = derive_blink_features(d, -1e9, 1.0)["pupil_mean_blink_weighted"]
    np.testing.assert_allclose(hi, -d["pupil_mean"])  # sign set by the given train mean, not the table's
    np.testing.assert_allclose(lo, d["pupil_mean"])
    d2 = d.copy()
    d2.loc[d2.index[50:], "blink_count"] += 100  # change "test" rows
    b = derive_blink_features(d2, 0.0, 1.0)["pupil_mean_blink_weighted"]
    c = derive_blink_features(d, 0.0, 1.0)["pupil_mean_blink_weighted"]
    # the first rows do not depend on later rows or on the whole-table statistics
    np.testing.assert_allclose(b.iloc[:50] / d2["pupil_mean"].iloc[:50], c.iloc[:50] / d["pupil_mean"].iloc[:50])


def test_include_derived_adds_recomputed_columns_and_extra_columns():
    d = df()
    des = build_design(d, include_derived=True, extra_columns=("Auditory",))
    assert {"blink_frequency", "pupil_mean_blink_weighted", "Auditory"} <= set(des.metrics)
    bf = d["blink_count"].rolling(10, min_periods=1).mean().to_numpy()
    np.testing.assert_allclose(des.blink_freq, bf[des.tr_index])


