import numpy as np
import pytest
from baseline_helpers import PLANTED

from hcp_et_fmri.baseline import analysis as an
from hcp_et_fmri.baseline.data import NETWORK_COLUMNS
from hcp_et_fmri.baseline.inference import max_stat_fwer, p_value

NOISE = [n for n in NETWORK_COLUMNS if n not in PLANTED]


@pytest.fixture(scope="module")
def results(subjects, cfg):
    w, a = an.run_within(subjects, cfg), an.run_across(subjects, cfg)
    null = an.run_null(subjects, cfg)
    obs_w = an.group_scores(w["scores"], w["targets"])
    obs_a = an.group_scores(a["scores"], a["targets"])
    return w, a, null, obs_w, obs_a


def test_planted_networks_significant_noise_networks_not(results):
    _, _, null, obs_w, obs_a = results
    for kind, obs in (("within", obs_w), ("across", obs_a)):
        r = obs["mean_r"].to_numpy()
        fwer = max_stat_fwer(r, null[kind])
        by = dict(zip(NETWORK_COLUMNS, fwer))
        for net in PLANTED:
            assert obs.loc[net, "mean_r"] > 0.3
            assert by[net] < 0.05, (kind, net, by[net])
        for net in NOISE:
            assert by[net] >= 0.05, (kind, net, by[net])
        assert (p_value(r, null[kind]) >= 1 / 40).all()


def test_noise_only_data_gives_near_zero_r(noise_subjects, cfg):
    w = an.run_within(noise_subjects, cfg)
    a = an.run_across(noise_subjects, cfg)
    assert abs(an.group_scores(w["scores"], w["targets"])["mean_r"].mean()) < 0.15
    assert abs(an.group_scores(a["scores"], a["targets"])["mean_r"].mean()) < 0.15


def test_score_tables_shape(results, subjects):
    w, a, *_ = results
    assert set(w["scores"]["subject"]) == set(subjects)
    assert len(a["scores"]) == len(subjects) * 13
    assert set(w["scores"]["fold"]) == {0, 1, 2, 3, 4}


def test_coefficients_recover_planted_metric_and_lag_sum(results, subjects, cfg):
    w, a, null, *_ = results
    pooled = an.pooled_coefficients(subjects, cfg)
    tab = an.coefficients(w, a, pooled, cfg.lags, null["coef_across"])
    for net, (metric, weight) in PLANTED.items():
        for analysis in ("within", "across"):
            sub = tab[(tab.analysis == analysis) & (tab.network == net)]
            top = sub.loc[sub.net_coef.abs().idxmax()]
            assert top.metric == metric and np.sign(top.net_coef) == np.sign(weight)
    assert tab[tab.analysis == "across"]["z_vs_null"].notna().all()


def test_reproducible_with_same_seed(subjects, cfg):
    a = an.run_null(subjects, cfg, n_perm=3)
    b = an.run_null(subjects, cfg, n_perm=3)
    np.testing.assert_array_equal(a["within"], b["within"])
    np.testing.assert_array_equal(a["across"], b["across"])


def test_null_independent_of_subject_order(subjects, cfg):
    rev = dict(reversed(list(subjects.items())))
    a = an.run_null(subjects, cfg, n_perm=2)["within"]
    b = an.run_null(rev, cfg, n_perm=2)["within"]
    np.testing.assert_allclose(a, b)


def test_filter_subjects_reports_drops(subjects, cfg):
    kept, tab = an.filter_subjects(subjects, cfg)
    assert len(kept) == 8 and (tab["n_dropped"] > 0).all()
    from dataclasses import replace
    kept, tab = an.filter_subjects(subjects, replace(cfg, min_valid_rows=10_000))
    assert not kept and not tab["included"].any()


def test_include_derived_runs(subjects, cfg):
    from dataclasses import replace
    few = dict(list(subjects.items())[:4])
    w = an.run_within(few, replace(cfg, include_derived=True))
    assert len(w["columns"]) == 13 * 3 and not w["scores"].empty
