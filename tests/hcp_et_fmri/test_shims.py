"""The old module names used by the notebook must keep working."""
import sys
from pathlib import Path

import pytest

SRC = str(Path(__file__).resolve().parents[2] / "src")

FMRI_NAMES = ["load_cifti_array", "read_dlabel_array", "read_label_table", "_GLASSER_NETWORK_MAP",
              "_region_code", "assign_network_name", "infer_hemi_from_name", "infer_lobe",
              "majority_map", "extract_parcel_timeseries", "load_confounds", "align_et_to_tr",
              "cosine_similarity_matrix", "canonical_hrf", "convolve_et_with_hrf",
              "build_et_bold_aligned", "ledoit_wolf_cov", "partial_correlation_lw",
              "clean_timeseries", "main"]
ET_NAMES = ["isnum", "et_process", "et_process_metrics"]


@pytest.fixture
def shims(monkeypatch):
    monkeypatch.syspath_prepend(SRC)
    import et_proccess
    import fmri_proccess
    return et_proccess, fmri_proccess


def test_all_old_names_exist(shims):
    et, fmri = shims
    assert [n for n in ET_NAMES if not hasattr(et, n)] == []
    assert [n for n in FMRI_NAMES if not hasattr(fmri, n)] == []


def test_main_is_extract_fmri(shims):
    from hcp_et_fmri.cifti import extract_fmri
    assert shims[1].main is extract_fmri
    assert shims[1]._GLASSER_NETWORK_MAP["FEF"] == "Dorsal Attention"
