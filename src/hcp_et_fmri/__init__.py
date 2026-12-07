"""Extract eye-tracking and fMRI features from the HCP 7T movie data and align them per TR.

Typical use is the command line (``hcp-et-fmri --help``). The building blocks below can also
be used directly from Python::

    from hcp_et_fmri import et_process, align_et_to_tr, extract_fmri
"""
from .alignment import AlignmentError, align_et_to_tr, extract_tr_onsets
from .atlas import (DEFAULT_NETWORK_SCHEME, GLASSER_NETWORK_MAP, NETWORK_SCHEMES,
                    assign_network_name, majority_map, read_dlabel_array, read_label_table)
from .cifti import extract_fmri, extract_parcel_timeseries
from .et_metrics import et_process_metrics
from .eyelink import et_process, parse_asc
from .hrf import canonical_hrf, convolve_et_with_hrf
from .merge import build_et_bold_aligned
from .stats import cosine_similarity_matrix, ledoit_wolf_cov, partial_correlation_lw

__version__ = "0.1.0"

__all__ = [
    "AlignmentError", "align_et_to_tr", "extract_tr_onsets",
    "DEFAULT_NETWORK_SCHEME", "GLASSER_NETWORK_MAP", "NETWORK_SCHEMES",
    "assign_network_name", "majority_map", "read_dlabel_array", "read_label_table",
    "extract_fmri", "extract_parcel_timeseries", "et_process_metrics", "et_process", "parse_asc",
    "canonical_hrf", "convolve_et_with_hrf", "build_et_bold_aligned",
    "cosine_similarity_matrix", "ledoit_wolf_cov", "partial_correlation_lw",
]
