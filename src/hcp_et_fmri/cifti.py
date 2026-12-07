"""Extract parcel and network time series from a BOLD CIFTI file.

``extract_fmri`` writes:

* ``parcel_metadata.csv``      one row per parcel (indexed by ``parcel_id``)
* ``parcel_timeseries.csv``    parcels x time (columns ``t0``, ``t1``, ...)
* ``network_timeseries.csv``   networks x time
* ``*_cleaned.csv``            optional versions after confound regression / filtering
"""
from __future__ import annotations

import logging
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from .atlas import (GLASSER_NETWORK_MAP, assign_network_name, infer_hemi_from_name, infer_lobe,
                    majority_map, read_dlabel_array, read_label_table)

log = logging.getLogger(__name__)


def load_cifti_array(fname):
    """Load a CIFTI file and return ``(data, image)`` with ``data`` shaped (grayordinates, time)."""
    img = nib.load(str(fname))
    data = img.get_fdata()
    if data.ndim != 2:
        raise ValueError("Unexpected CIFTI array shape: %s" % (data.shape,))
    # Typical grayordinates ~90k, typical time points < 5k: if dim0 < dim1 it is (time, gray)
    if data.shape[0] < data.shape[1]:
        data = data.T
    return data, img


def extract_parcel_timeseries(dt_data, parcel_arr, parcel_ids):
    """Average the grayordinates of each parcel.

    Parameters
    ----------
    dt_data : (grayordinates x time) array.
    parcel_arr : (grayordinates,) array of parcel ids.
    parcel_ids : parcel ids to extract. A parcel with no grayordinates gives a NaN row.

    Returns
    -------
    (n_parcels x n_time) array.
    """
    ts = []
    for pid in parcel_ids:
        mask = parcel_arr == pid
        if mask.sum() == 0:
            ts.append(np.full(dt_data.shape[1], np.nan))
        else:
            ts.append(np.nanmean(dt_data[mask, :], axis=0))
    return np.vstack(ts)


def load_confounds(confound_file):
    """Read a confound table (csv, or whitespace/tab delimited) as a (time x confounds) array."""
    try:
        df = pd.read_csv(confound_file, sep=None, engine="python")
    except Exception:
        df = pd.read_csv(confound_file, sep=r"\s+", header=None)
    return df.values


def _nilearn_clean():
    try:
        from nilearn.signal import clean
        return clean
    except Exception:
        return None


def clean_timeseries(ts_array, confounds=None, tr=None, high_pass=None, low_pass=None):
    """Detrend, filter, regress confounds and standardise (nilearn). ``ts_array`` is (features x time)."""
    nilearn_clean = _nilearn_clean()
    if nilearn_clean is None:
        raise RuntimeError("nilearn is required for cleaning. Install with `pip install nilearn`")
    cleaned = nilearn_clean(signals=ts_array.T, confounds=confounds, t_r=tr, detrend=True,
                            low_pass=low_pass, high_pass=high_pass, standardize=True)
    return cleaned.T


def _time_columns(n):
    return [f"t{t}" for t in range(n)]


def load_bold(bold, tr=None):
    """Load a BOLD file (CIFTI ``.dtseries.nii`` or 4-D NIfTI).

    Returns ``(data, tr)``: ``data`` is (grayordinates or voxels x time); ``tr`` is the given
    value, or the one found in the file header (None if not found).
    """
    bold_f = Path(bold)
    log.info("Loading bold file: %s", bold_f)
    if ".dtseries.nii" in bold_f.name:
        dt_data, dt_img = load_cifti_array(bold_f)
        log.info("CIFTI data shape (gray x time): %s", dt_data.shape)
        try:
            step = getattr(dt_img.header.get_index_map(0), "step", None)
            if tr is None:
                tr = float(step) if step is not None else None
        except Exception:
            pass
        return dt_data, tr

    nii = nib.load(str(bold_f))
    data = nii.get_fdata()
    if data.ndim != 4:
        raise ValueError("Unexpected NIfTI dims: %s" % (data.shape,))
    dt_data = data.reshape(np.prod(data.shape[:3]), data.shape[3])
    log.info("NIfTI volumetric data loaded -> voxels x time: %s", dt_data.shape)
    if tr is None:
        tr = nii.header.get_zooms()[-1]
    return dt_data, tr


def load_labels(glasser, yeo, dt_data):
    """Load both dlabel files and make their lengths agree with the BOLD data.

    A longer Yeo array is truncated to the Glasser length; BOLD rows beyond the Glasser length
    (e.g. subcortex) are dropped. Returns ``(dt_data, glasser_arr, glasser_table, yeo_arr, yeo_table)``.
    """
    log.info("Loading Glasser dlabel: %s", glasser)
    glasser_arr, glasser_img = read_dlabel_array(glasser)
    glasser_table = read_label_table(glasser_img)
    yeo_arr, yeo_img = read_dlabel_array(yeo)
    yeo_table = read_label_table(yeo_img)

    if glasser_arr.shape[0] != yeo_arr.shape[0]:
        log.warning("Glasser and Yeo label arrays have different length: %d vs %d. They should "
                    "share the fs_LR 32k grayordinate ordering.", glasser_arr.shape[0], yeo_arr.shape[0])
        if yeo_arr.shape[0] > glasser_arr.shape[0]:
            log.info("Truncating Yeo (%d) to match Glasser (%d).", yeo_arr.shape[0], glasser_arr.shape[0])
            yeo_arr = yeo_arr[:glasser_arr.shape[0]]
    if glasser_arr.shape[0] != dt_data.shape[0]:
        if dt_data.shape[0] >= glasser_arr.shape[0]:
            log.info("dt_data rows >= glasser labels; assuming the first N rows are cortex ordering.")
            dt_data = dt_data[:glasser_arr.shape[0], :]
        else:
            raise ValueError("dt_data has fewer grayordinates (%d) than glasser labels (%d). "
                             "Can't proceed." % (dt_data.shape[0], glasser_arr.shape[0]))
    return dt_data, glasser_arr, glasser_table, yeo_arr, yeo_table


def build_parcel_metadata(glasser_arr, yeo_arr, glasser_table, yeo_table,
                          network_map=GLASSER_NETWORK_MAP):
    """One row per Glasser parcel: name, hemisphere, lobe, network and best-overlap Yeo label.

    Returns a DataFrame indexed by ``parcel_id``.
    """
    mm = majority_map(glasser_arr, yeo_arr)
    rows = []
    for pid in sorted(int(k) for k in mm.keys()):
        name = glasser_table.get(pid, {"name": f"parcel_{pid}", "rgba": None})["name"]
        yeo_id, cnt, frac = mm[pid]
        if yeo_id is not None and yeo_id in yeo_table:
            yeo_lbl = yeo_table.get(yeo_id, {}).get("name")
        else:
            yeo_lbl = f"yeo_{yeo_id}" if yeo_id else ""
        rows.append({"parcel_id": pid, "parcel_name": name,
                     "hemisphere": infer_hemi_from_name(name), "lobe": infer_lobe(name),
                     "network_name": assign_network_name(name, network_map),
                     "yeo_id": yeo_id, "yeo_label": yeo_lbl,
                     "overlap_count": cnt, "overlap_fraction": frac})
    return pd.DataFrame(rows).set_index("parcel_id")


def _network_members(meta_df):
    """``{network name: [parcel ids]}`` in alphabetical network order, 'Unknown' and blanks excluded."""
    members = meta_df.groupby("network_name").apply(lambda df: list(df.index), include_groups=False).to_dict()
    return {k: v for k, v in members.items() if k and k != "Unknown"}


def _average_by_network(parcel_ts, members, parcel_ids):
    """Mean over each network's parcels. Returns ``(names, array)`` or ``([], None)``."""
    position = {pid: i for i, pid in enumerate(parcel_ids)}
    names, rows = [], []
    for name, pids in members.items():
        idx = [position[p] for p in pids if p in position]
        if idx:
            rows.append(np.nanmean(parcel_ts[idx, :], axis=0))
            names.append(name)
    return (names, np.vstack(rows)) if rows else ([], None)


def build_network_timeseries(parcel_ts, meta_df, parcel_ids):
    """Average parcel time series within each functional network.

    Returns ``(net_df, members)``: ``net_df`` is networks x time (or None if no network has
    parcels), ``members`` maps network name to parcel ids.
    """
    members = _network_members(meta_df)
    names, arr = _average_by_network(parcel_ts, members, parcel_ids)
    if arr is None:
        return None, members
    net_df = pd.DataFrame(arr, index=names, columns=_time_columns(arr.shape[1]))
    log.info("%d networks: %s", len(names), names)
    return net_df, members


def extract_fmri(bold, glasser, yeo, confounds=None, outdir="./hcp_output", tr=None,
                 high_pass=0.01, low_pass=None, network_map=GLASSER_NETWORK_MAP):
    """Extract parcel and network time series from a BOLD file and write them to ``outdir``.

    Parameters
    ----------
    bold : CIFTI ``.dtseries.nii`` (or 4-D NIfTI) BOLD file.
    glasser : Glasser parcellation ``.dlabel.nii``.
    yeo : second ``.dlabel.nii`` (e.g. RSN networks); only used for the ``yeo_*`` metadata columns.
    confounds : optional confound file (needs the ``nilearn`` extra) to produce ``*_cleaned.csv``.
    outdir : output folder (created).
    tr, high_pass, low_pass : used only for cleaning. ``tr`` defaults to the file header value.
    network_map : ``{region code: network name}``; default is the 13-network Glasser scheme.

    Returns
    -------
    ``(parcel_ts_df, net_df, meta_df)``
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    dt_data, tr = load_bold(bold, tr)
    dt_data, glasser_arr, glasser_table, yeo_arr, yeo_table = load_labels(glasser, yeo, dt_data)

    log.info("Computing parcel -> network mapping by majority overlap...")
    meta_df = build_parcel_metadata(glasser_arr, yeo_arr, glasser_table, yeo_table, network_map)
    meta_df.to_csv(outdir / "parcel_metadata.csv")
    parcel_ids = [int(p) for p in meta_df.index]

    log.info("Extracting parcel timeseries (averaging grayordinates per parcel)...")
    parcel_ts = extract_parcel_timeseries(dt_data, glasser_arr, parcel_ids)
    parcel_ts_df = pd.DataFrame(parcel_ts, index=parcel_ids, columns=_time_columns(parcel_ts.shape[1]))
    parcel_ts_df.to_csv(outdir / "parcel_timeseries.csv", index=True)

    log.info("Computing network timeseries (by functional network name)...")
    net_df, members = build_network_timeseries(parcel_ts, meta_df, parcel_ids)
    if net_df is not None:
        net_df.to_csv(outdir / "network_timeseries.csv")

    if confounds:
        if _nilearn_clean() is None:
            log.warning("nilearn is not installed; cannot clean. Install it to use confounds.")
        else:
            log.info("Cleaning parcel timeseries with confounds %s and filtering...", confounds)
            cleaned = clean_timeseries(parcel_ts, confounds=load_confounds(confounds), tr=tr,
                                       high_pass=high_pass, low_pass=low_pass)
            pd.DataFrame(cleaned, index=parcel_ids, columns=_time_columns(cleaned.shape[1])
                         ).to_csv(outdir / "parcel_timeseries_cleaned.csv")
            if net_df is not None:
                names, arr = _average_by_network(cleaned, members, parcel_ids)
                if arr is not None:
                    pd.DataFrame(arr, index=names, columns=_time_columns(arr.shape[1])
                                 ).to_csv(outdir / "network_timeseries_cleaned.csv")

    log.info("Done. Outputs in: %s", outdir)
    return parcel_ts_df, net_df, meta_df
