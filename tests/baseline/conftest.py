"""Fixtures for the baseline tests."""
import pytest
from baseline_helpers import make_subjects

from hcp_et_fmri.baseline import BaselineConfig


@pytest.fixture(scope="module")
def cfg():
    return BaselineConfig(purge=8, min_shift=30, min_valid_rows=100, n_perm=39, seed=3)


@pytest.fixture(scope="module")
def subjects():
    return make_subjects()


@pytest.fixture(scope="module")
def noise_subjects():
    return make_subjects(plant=False, seed=7)


