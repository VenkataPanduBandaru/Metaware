import numpy as np

from hcp_et_fmri.baseline.inference import bh_fdr, max_stat_fwer, p_value


def test_p_value_bounds_and_toy():
    null = np.arange(10.0)[:, None]
    assert p_value(np.array([100.0]), null)[0] == 1 / 11
    assert p_value(np.array([-1.0]), null)[0] == 1.0
    assert p_value(np.array([5.0]), null)[0] == (1 + 5) / 11


def test_fwer_not_below_raw():
    rng = np.random.default_rng(0)
    null = rng.standard_normal((200, 6)) * np.array([1, 2, 3, 1, 1, 1])
    obs = np.array([0.5, 4.0, 1.0, 3.0, -1.0, 0.0])
    assert (max_stat_fwer(obs, null) >= p_value(obs, null) - 1e-12).all()
    assert (max_stat_fwer(obs, null) <= 1).all()


def test_bh_known_values_and_monotone():
    q = bh_fdr(np.array([0.01, 0.04, 0.03, 0.5]))
    np.testing.assert_allclose(q, [0.04, 0.16 / 3, 0.16 / 3, 0.5])
    p = np.random.default_rng(1).uniform(size=50)
    qs = bh_fdr(p)[np.argsort(p)]
    assert (np.diff(qs) >= -1e-12).all() and qs.max() <= 1 and (bh_fdr(p) >= p - 1e-12).all()

