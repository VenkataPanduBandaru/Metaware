"""Parcel naming, network assignment and label-table helpers for CIFTI ``.dlabel.nii`` atlases."""
from __future__ import annotations

import logging

import nibabel as nib
import numpy as np

log = logging.getLogger(__name__)

# Glasser region -> functional network mapping (the project's custom 13-network scheme).
# This is a project choice, not an official atlas. In particular FEF is placed in
# "Dorsal Attention". Each entry maps a region code (without the L_/R_ prefix and the
# _ROI suffix) to a network name.
#
# Known quirk, kept so results stay identical: the key "10r" appears twice below
# (first "Default Mode", later "Orbito-Affective"). Python keeps the last value, so
# "10r" is "Orbito-Affective".
GLASSER_NETWORK_MAP = {
    # Primary Visual
    "V1": "Primary Visual",
    # Secondary Visual
    "V2": "Secondary Visual", "V3": "Secondary Visual", "V4": "Secondary Visual",
    "V4t": "Secondary Visual", "MT": "Secondary Visual", "MST": "Secondary Visual",
    "V3A": "Secondary Visual", "V3B": "Secondary Visual", "V6": "Secondary Visual",
    "V6A": "Secondary Visual", "V7": "Secondary Visual", "V8": "Secondary Visual",
    "FFC": "Secondary Visual", "VVC": "Secondary Visual", "PIT": "Secondary Visual",
    "LO1": "Secondary Visual", "LO2": "Secondary Visual", "LO3": "Secondary Visual",
    "V3CD": "Secondary Visual", "PH": "Secondary Visual",
    # Auditory
    "A1": "Auditory", "LBelt": "Auditory", "MBelt": "Auditory", "PBelt": "Auditory",
    "A4": "Auditory", "A5": "Auditory", "RI": "Auditory", "52": "Auditory",
    "TA2": "Auditory", "STGa": "Auditory",
    # Somatomotor
    "4": "Somatomotor", "3a": "Somatomotor", "3b": "Somatomotor",
    "1": "Somatomotor", "2": "Somatomotor",
    "5ROI": "Somatomotor", "5m": "Somatomotor", "5mv": "Somatomotor",
    "MI": "Somatomotor",
    # Cingulo-Opercular
    "a24": "Cingulo-Opercular",
    "SCEF": "Cingulo-Opercular", "6r": "Cingulo-Opercular",
    "AVI": "Cingulo-Opercular", "AAIC": "Cingulo-Opercular",
    "FOP1": "Cingulo-Opercular", "FOP2": "Cingulo-Opercular",
    "FOP3": "Cingulo-Opercular", "FOP4": "Cingulo-Opercular",
    "FOP5": "Cingulo-Opercular", "Ig": "Cingulo-Opercular",
    "PoI1": "Cingulo-Opercular", "PoI2": "Cingulo-Opercular",
    "43": "Cingulo-Opercular", "OP4": "Cingulo-Opercular",
    "OP1": "Cingulo-Opercular", "OP2-3": "Cingulo-Opercular",
    "PI": "Cingulo-Opercular", "Pir": "Cingulo-Opercular",
    # Default Mode
    "31pv": "Default Mode", "PGi": "Default Mode", "d32": "Default Mode",
    "10v": "Default Mode", "31pd": "Default Mode", "31a": "Default Mode",
    "d23ab": "Default Mode", "v23ab": "Default Mode", "23c": "Default Mode",
    "23d": "Default Mode", "p32": "Default Mode", "s32": "Default Mode",
    "a32pr": "Default Mode", "p32pr": "Default Mode", "p24": "Default Mode",
    "p24pr": "Default Mode", "a24pr": "Default Mode", "24dd": "Default Mode",
    "24dv": "Default Mode", "25": "Default Mode", "33pr": "Default Mode",
    "10r": "Default Mode", "10d": "Default Mode", "10pp": "Default Mode",
    "a10p": "Default Mode", "p10p": "Default Mode",
    "PCV": "Default Mode", "RSC": "Default Mode", "POS1": "Default Mode",
    "POS2": "Default Mode", "ProS": "Default Mode", "PreS": "Default Mode",
    "EC": "Default Mode", "PeEc": "Default Mode", "H": "Default Mode",
    # Dorsal Attention
    "LIPd": "Dorsal Attention", "LIPv": "Dorsal Attention",
    "VIP": "Dorsal Attention", "IPS1": "Dorsal Attention",
    "MIP": "Dorsal Attention", "AIP": "Dorsal Attention",
    "7AROI": "Dorsal Attention", "7Am": "Dorsal Attention",
    "7PC": "Dorsal Attention", "7PROI": "Dorsal Attention", "7Pm": "Dorsal Attention",
    "7m": "Dorsal Attention", "IP0": "Dorsal Attention",
    "IP1": "Dorsal Attention", "IP2": "Dorsal Attention",
    "DVT": "Dorsal Attention", "FST": "Dorsal Attention",
    "FEF": "Dorsal Attention",
    # Frontoparietal
    "9-46d": "Frontoparietal", "p9-46v": "Frontoparietal", "a9-46v": "Frontoparietal",
    "IFSa": "Frontoparietal", "IFSp": "Frontoparietal",
    "IFJa": "Frontoparietal", "IFJp": "Frontoparietal",
    "46": "Frontoparietal", "9a": "Frontoparietal", "9m": "Frontoparietal",
    "9p": "Frontoparietal", "8Ad": "Frontoparietal", "8Av": "Frontoparietal",
    "8BM": "Frontoparietal", "8BROI": "Frontoparietal", "8C": "Frontoparietal",
    "i6-8": "Frontoparietal", "s6-8": "Frontoparietal",
    "PF": "Frontoparietal", "PFcm": "Frontoparietal", "PFm": "Frontoparietal",
    "PFop": "Frontoparietal", "PFt": "Frontoparietal",
    "PGs": "Frontoparietal", "PGp": "Frontoparietal",
    # Language
    "44": "Language", "45": "Language", "55b": "Language",
    "PSROI": "Language", "STSda": "Language", "STSdp": "Language",
    "STSva": "Language", "STSvp": "Language", "STV": "Language",
    "PHT": "Language", "TE1a": "Language", "TE1m": "Language",
    "TE1p": "Language", "TE2a": "Language", "TE2p": "Language",
    "TF": "Language",
    # Posterior Multimodal
    "TPOJ1": "Posterior Multimodal", "TPOJ2": "Posterior Multimodal",
    "TPOJ3": "Posterior Multimodal",
    "PHA1": "Posterior Multimodal", "PHA2": "Posterior Multimodal",
    "PHA3": "Posterior Multimodal",
    # Ventral Multimodal
    "VMV1": "Ventral Multimodal", "VMV2": "Ventral Multimodal",
    "VMV3": "Ventral Multimodal",
    # Orbito-Affective
    "13l": "Orbito-Affective", "10r": "Orbito-Affective",
    "OFC": "Orbito-Affective", "pOFC": "Orbito-Affective",
    "11l": "Orbito-Affective", "47s": "Orbito-Affective",
    "47m": "Orbito-Affective", "47l": "Orbito-Affective",
    "a47r": "Orbito-Affective", "p47r": "Orbito-Affective",
    # Premotor / other frontal
    "6a": "Premotor", "6d": "Premotor", "6ma": "Premotor",
    "6mp": "Premotor", "6v": "Premotor", "PEF": "Premotor",
    "SFROI": "Premotor",
    # L-suffix variants (same region, lateral subdivision)
    "PSL": "Language", "SFL": "Premotor",
    "5L": "Somatomotor", "7AL": "Dorsal Attention",
    "7PL": "Dorsal Attention", "8BL": "Frontoparietal",
    # Temporal pole
    "TGd": "Default Mode", "TGv": "Orbito-Affective",
}

# Registry of network schemes selectable by name (CLI ``--network-scheme``).
# To add another atlas, add a ``{region_code: network_name}`` dict here.
NETWORK_SCHEMES = {"glasser13": GLASSER_NETWORK_MAP}
DEFAULT_NETWORK_SCHEME = "glasser13"


def read_dlabel_array(dlabel_fn):
    """Load a ``.dlabel.nii`` file and return ``(labels, image)``.

    ``labels`` is a 1-D integer array with one label id per grayordinate. If the file holds
    several maps (fewer than 50), the first map is used.
    """
    img = nib.load(str(dlabel_fn))
    data = img.get_fdata()

    if data.ndim > 1:
        # (n_maps, n_vertices) with few maps: pick the first map
        if data.shape[0] < data.shape[1] and data.shape[0] < 50:
            log.info("Multi-map dlabel detected %s. Using first map (index 0).", data.shape)
            data = data[0]
        # (n_vertices, n_maps): pick the first map
        elif data.shape[1] < data.shape[0] and data.shape[1] < 50:
            log.info("Multi-map dlabel detected %s. Using first map (index 0).", data.shape)
            data = data[:, 0]

    arr = data.squeeze().astype(int)
    arr = arr.reshape(-1)
    return arr, img


def read_label_table(nibimg):
    """Extract ``{label id: {"name": str, "rgba": tuple or None}}`` from a CIFTI2 dlabel image.

    Reads ``named_maps[0].label_table`` (background label 0 is skipped). If that is not
    available, falls back to generic names ``parcel_<id>`` for each id found in the data.
    """
    tbl = {}
    try:
        named = list(nibimg.header.get_index_map(0).named_maps)
        if named:
            for key, lbl in named[0].label_table.items():
                if key == 0:
                    continue  # skip background
                tbl[int(key)] = {
                    "name": str(lbl.label) if lbl.label else f"parcel_{int(key)}",
                    "rgba": getattr(lbl, "rgba", None),
                }
    except Exception:  # unusual header layout: use the fallback below
        pass

    if not tbl:
        try:
            arr = nibimg.get_fdata().squeeze().astype(int)
            for pid in np.unique(arr):
                if pid == 0:
                    continue
                tbl[int(pid)] = {"name": f"parcel_{int(pid)}", "rgba": None}
        except Exception:
            pass
    return tbl


def _region_code(parcel_name: str) -> str:
    """Strip the L_/R_ prefix and the _ROI suffix to get the bare region code."""
    code = parcel_name
    for prefix in ("L_", "R_"):
        if code.startswith(prefix):
            code = code[len(prefix):]
            break
    if code.endswith("_ROI"):
        code = code[:-4]
    return code


def assign_network_name(parcel_name: str, network_map: dict = GLASSER_NETWORK_MAP) -> str:
    """Return the network name for a Glasser parcel name, or ``"Unknown"``."""
    return network_map.get(_region_code(parcel_name), "Unknown")


def infer_hemi_from_name(name) -> str:
    """Return ``"L"`` or ``"R"`` from a parcel name prefix, or ``""`` if unknown."""
    if not isinstance(name, str):
        return ""
    if name.startswith(("L_", "lh_", "L-", "Left")):
        return "L"
    if name.startswith(("R_", "rh_", "R-", "Right")):
        return "R"
    return ""


def infer_lobe(name) -> str:
    """Rough lobe label from the region code (prefix heuristics; ``"Other"`` if none match)."""
    if not isinstance(name, str):
        return "Other"
    s = name.split("_")[-1].upper()
    if s.startswith(("V", "MT", "MST", "PH", "VVC")):
        return "Occipital"
    if s.startswith(("7", "PG", "PF", "LIP", "IP", "POS")):
        return "Parietal"
    if s.startswith(("23", "24", "25", "32", "33", "SCEF", "PCC")):
        return "Cingulate"
    if s.startswith(("1", "2", "3", "4", "6", "8", "9", "10", "11", "44", "45", "46", "47",
                     "IFG", "PM", "FEF")):
        return "Frontal"
    if s.startswith(("TE", "TG", "ST", "PHC", "TP", "TF", "TA", "PBELT", "A1")):
        return "Temporal"
    if s.startswith(("INS", "MI", "OP")):
        return "Insular"
    if s.startswith(("S1", "SM", "3a", "3b")):
        return "Sensorimotor"
    return "Other"


def majority_map(glasser_arr, yeo_arr):
    """For each Glasser parcel id, find the second-atlas label with the largest vertex overlap.

    Returns ``{parcel_id: (best_label_id or None, overlap_count, overlap_fraction)}``.
    Label 0 (unassigned) is ignored.
    """
    mapping = {}
    unique_gl = np.unique(glasser_arr)
    unique_gl = unique_gl[unique_gl != 0]
    for pid in unique_gl:
        mask = glasser_arr == pid
        if mask.sum() == 0:
            mapping[int(pid)] = (None, 0, 0.0)
            continue
        vals, cnts = np.unique(yeo_arr[mask], return_counts=True)
        valid = vals != 0
        vals = vals[valid]
        cnts = cnts[valid]
        if len(cnts) == 0:
            mapping[int(pid)] = (None, 0, 0.0)
        else:
            best_idx = np.argmax(cnts)
            best_cnt = int(cnts[best_idx])
            mapping[int(pid)] = (int(vals[best_idx]), best_cnt, best_cnt / float(mask.sum()))
    return mapping
