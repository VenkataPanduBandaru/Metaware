import numpy as np
import pandas as pd

from hcp_et_fmri.hrf import canonical_hrf, convolve_et_with_hrf
from hcp_et_fmri.merge import build_et_bold_aligned
from hcp_et_fmri.stats import cosine_similarity_matrix, partial_correlation_lw


def test_canonical_hrf_peaks_at_one_at_index_5():
    hrf = canonical_hrf(tr=1.0)
    assert hrf.max() == 1.0 and int(np.argmax(hrf)) == 5
    assert hrf.min() < 0  # undershoot


def test_convolve_restores_nans_and_skips_valid_frac():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0, 2.0, 1.0, 0.0, 1.0, 2.0],
                       "valid_frac": [1.0] * 8})
    out = convolve_et_with_hrf(df)
    assert np.isnan(out.loc[1, "a"]) and out["a"].notna().sum() == 7
    assert out["valid_frac"].tolist() == df["valid_frac"].tolist()
    assert list(out.columns) == list(df.columns)


def test_convolve_leaves_column_with_too_few_values():
    df = pd.DataFrame({"a": [np.nan, 1.0, np.nan, np.nan]})
    assert convolve_et_with_hrf(df)["a"].equals(df["a"])


def _et_and_net(n_et=12, n_bold=12):
    et = pd.DataFrame({"tr_onset_ms": np.arange(n_et) * 1000.0,
                       "blink_count": np.arange(n_et) % 3,
                       "pupil_mean": np.linspace(900, 1100, n_et)})
    et.index.name = "TR"
    net = pd.DataFrame(np.random.default_rng(0).normal(size=(2, n_bold)), index=["Net A", "Net B"],
                       columns=[f"t{i}" for i in range(n_bold)])
    return et, net


def test_build_et_bold_aligned_columns_and_rows():
    et, net = _et_and_net()
    out = build_et_bold_aligned(et, net)
    assert "tr_onset_ms" not in out.columns
    assert list(out.columns) == ["blink_count", "pupil_mean", "Net A", "Net B",
                                 "blink_frequency", "pupil_mean_blink_weighted"]
    assert len(out) == 12 and out.index.name == "TR"
    assert set(np.sign(out["pupil_mean_blink_weighted"] / out["pupil_mean"]).dropna()) <= {1.0, -1.0}


def test_build_et_bold_aligned_keeps_common_length():
    et, net = _et_and_net(n_et=12, n_bold=20)
    assert len(build_et_bold_aligned(et, net)) == 12


def test_partial_correlation_symmetric_unit_diagonal():
    rng = np.random.default_rng(1)
    base = rng.normal(size=200)
    df = pd.DataFrame({"a": base, "b": base + rng.normal(size=200), "c": rng.normal(size=200),
                       "const": 1.0, "nan": np.nan})
    pc, info = partial_correlation_lw(df)
    assert list(pc.columns) == ["a", "b", "c"]
    assert set(info["dropped"]) == {"const", "nan"}
    assert np.allclose(pc.values, pc.values.T) and np.allclose(np.diag(pc.values), 1.0)


def test_cosine_similarity_matrix_shape_and_range():
    et, net = _et_and_net()
    et = et[["blink_count", "pupil_mean"]]
    cos = cosine_similarity_matrix(et, net.T.reset_index(drop=True))
    assert cos.shape == (2, 2) and list(cos.index) == ["blink_count", "pupil_mean"]
    assert (cos.abs().values <= 1 + 1e-9).all()
