"""Compatibility shim: the code now lives in the ``hcp_et_fmri`` package.

Kept so ``import fmri_proccess as fmri`` in existing notebooks still works. ``main`` is
``hcp_et_fmri.cifti.extract_fmri`` (same arguments as the old ``main``).
"""
from hcp_et_fmri.alignment import align_et_to_tr
from hcp_et_fmri.atlas import (GLASSER_NETWORK_MAP, _region_code, assign_network_name,
                               infer_hemi_from_name, infer_lobe, majority_map,
                               read_dlabel_array, read_label_table)
from hcp_et_fmri.cifti import (clean_timeseries, extract_fmri, extract_parcel_timeseries,
                               load_cifti_array, load_confounds)
from hcp_et_fmri.hrf import canonical_hrf, convolve_et_with_hrf
from hcp_et_fmri.merge import build_et_bold_aligned
from hcp_et_fmri.stats import cosine_similarity_matrix, ledoit_wolf_cov, partial_correlation_lw

_GLASSER_NETWORK_MAP = GLASSER_NETWORK_MAP  # old private name
main = extract_fmri
