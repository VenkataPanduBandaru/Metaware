import numpy as np

from hcp_et_fmri.atlas import (GLASSER_NETWORK_MAP, NETWORK_SCHEMES, assign_network_name,
                               infer_hemi_from_name, majority_map)
from hcp_et_fmri.cifti import extract_parcel_timeseries


def test_assign_network_name():
    assert assign_network_name("L_FEF_ROI") == "Dorsal Attention"
    assert assign_network_name("R_V1_ROI") == "Primary Visual"
    assert assign_network_name("L_NotARegion_ROI") == "Unknown"


def test_duplicate_10r_key_resolves_to_orbito_affective():
    """The map literal lists '10r' twice (Default Mode, then Orbito-Affective); the last wins."""
    assert assign_network_name("L_10r_ROI") == "Orbito-Affective"


def test_custom_network_map_and_registry():
    assert assign_network_name("L_V1_ROI", {"V1": "Mine"}) == "Mine"
    assert NETWORK_SCHEMES["glasser13"] is GLASSER_NETWORK_MAP
    assert len(set(GLASSER_NETWORK_MAP.values())) == 13


def test_infer_hemi():
    assert infer_hemi_from_name("L_V1_ROI") == "L" and infer_hemi_from_name("R_V1_ROI") == "R"
    assert infer_hemi_from_name("V1") == "" and infer_hemi_from_name(None) == ""


def test_majority_map():
    glasser = np.array([1, 1, 1, 2, 2, 0])
    yeo = np.array([5, 5, 6, 7, 0, 7])
    mm = majority_map(glasser, yeo)
    assert mm[1] == (5, 2, 2 / 3)
    assert mm[2] == (7, 1, 0.5)


def test_extract_parcel_timeseries_averages_and_marks_empty_parcels():
    data = np.array([[1.0, 2.0], [3.0, 4.0], [10.0, 20.0]])
    parcels = np.array([1, 1, 2])
    out = extract_parcel_timeseries(data, parcels, [1, 2, 3])
    assert np.allclose(out[0], [2.0, 3.0]) and np.allclose(out[1], [10.0, 20.0])
    assert np.isnan(out[2]).all()
