"""Align eye-tracking data to fMRI TRs."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

#: Pattern of the per-TR marker the HCP 7T movie scripts write into the EyeLink recording.
TR_MARKER = r"TRIALID\s+(\d+)"

#: Columns of the table returned by :func:`align_et_to_tr` (index is ``TR``, starting at 0).
ALIGNED_COLUMNS = [
    "tr_onset_ms", "fix_count", "fix_dur_mean_ms", "fix_dur_total_ms", "sacc_count",
    "sacc_vel_mean", "blink_count", "gaze_x_mean", "gaze_y_mean", "gaze_x_std", "gaze_y_std",
    "pupil_mean", "valid_frac",
]


class AlignmentError(ValueError):
    """The eye-tracking recording cannot be aligned to the fMRI run (for example it has no
    per-TR markers, or its TR count differs from the BOLD TR count)."""


def extract_tr_onsets(msgs_df: pd.DataFrame) -> np.ndarray:
    """Return the EyeLink timestamps (ms) of every TR onset, ordered by TR number.

    Each ``TRIALID <n>`` message marks the EyeLink clock time of TR ``n``. Returns an empty
    array when no such message exists.
    """
    if msgs_df is None or len(msgs_df) == 0:
        return np.array([], dtype=float)
    trialid = msgs_df[msgs_df["msg"].str.match(TR_MARKER, na=False)].copy()
    if len(trialid) == 0:
        return np.array([], dtype=float)
    trialid["tr_num"] = trialid["msg"].str.extract(TR_MARKER)[0].astype(int)
    trialid = trialid.sort_values("tr_num").reset_index(drop=True)
    return trialid["time"].values.astype(float)


def align_et_to_tr(samples_df: pd.DataFrame, events_df: pd.DataFrame, summary_path,
                   msgs_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Bin eye-tracking features into fMRI TR windows.

    TR onsets are taken from the ``TRIALID`` messages in ``msgs_df`` (the exact eye-tracker
    time of each TR). If ``msgs_df`` is None, onsets are derived from the summary csv instead
    (``TRonset`` + k * TR length), which is only approximate.

    Parameters
    ----------
    samples_df : samples with ``time`` (ms), ``gx``, ``gy`` (pixels) and optionally ``gp``.
    events_df : fixation/saccade/blink events with ``start``, ``end``, ``dur`` (ms).
    summary_path : the HCP ``*_eyetrack_summary.csv`` (TRcount, TRduration, TRonset).
    msgs_df : messages with columns ``time``, ``msg``.

    Returns
    -------
    DataFrame indexed by TR with the columns in :data:`ALIGNED_COLUMNS`.

    Raises
    ------
    AlignmentError
        If ``msgs_df`` is given but holds fewer than 2 TR onsets. One onset cannot define a
        TR window; some HCP subjects only have ``TRIALID 1``.
    """
    summary = pd.read_csv(summary_path)
    row = summary.iloc[0]
    n_trs = int(row["TRcount"])
    tr_dur_s = float(row["TRduration"])
    tr_len_ms = (tr_dur_s / n_trs) * 1000.0  # about 1000 ms per TR

    if msgs_df is not None:
        tr_onsets_ms = extract_tr_onsets(msgs_df)
        if len(tr_onsets_ms) < 2:
            raise AlignmentError(
                f"found {len(tr_onsets_ms)} TR onset marker(s) (TRIALID messages) in the "
                f"eye-tracking file; at least 2 are needed to align it to the fMRI TRs")
        n_trs = len(tr_onsets_ms)
        # A TR window runs from its onset to the next onset (+tr_len_ms for the last TR)
        tr_ends_ms = np.append(tr_onsets_ms[1:], tr_onsets_ms[-1] + tr_len_ms)
        log.info("Using %d TRIALID messages as TR onsets (ET time %.0f ms to %.0f ms).",
                 n_trs, tr_onsets_ms[0], tr_ends_ms[-1])
    else:
        # TRonset is in seconds from the start of the recording
        tr_onset_ms = float(row["TRonset"]) * 1000.0
        tr_onsets_ms = tr_onset_ms + np.arange(n_trs) * tr_len_ms
        tr_ends_ms = tr_onsets_ms + tr_len_ms
        log.info("No msgs_df provided; using summary-derived TR windows.")

    t = samples_df["time"].values
    gx = samples_df["gx"].values
    gy = samples_df["gy"].values
    gp = samples_df["gp"].values if "gp" in samples_df.columns else np.full(len(t), np.nan)

    fixations = events_df[events_df["type"] == "fixation"]
    saccades = events_df[events_df["type"] == "saccade"]
    blinks = events_df[events_df["type"] == "blink"]

    records = []
    for i in range(n_trs):
        t0 = tr_onsets_ms[i]
        t1 = tr_ends_ms[i]

        mask_s = (t >= t0) & (t < t1)
        n_samples = mask_s.sum()

        gx_win = gx[mask_s]
        gy_win = gy[mask_s]
        gp_win = gp[mask_s]

        valid_mask = np.isfinite(gx_win) & np.isfinite(gy_win)
        valid_frac = valid_mask.sum() / n_samples if n_samples > 0 else np.nan

        fix_win = fixations[(fixations["start"] >= t0) & (fixations["start"] < t1)]
        sacc_win = saccades[(saccades["start"] >= t0) & (saccades["start"] < t1)]
        blink_win = blinks[(blinks["start"] >= t0) & (blinks["start"] < t1)]

        records.append({
            "TR": i,
            "tr_onset_ms": t0,
            "fix_count": len(fix_win),
            "fix_dur_mean_ms": fix_win["dur"].mean() if len(fix_win) > 0 else np.nan,
            "fix_dur_total_ms": fix_win["dur"].sum() if len(fix_win) > 0 else 0.0,
            "sacc_count": len(sacc_win),
            "sacc_vel_mean": sacc_win["peak_vel"].mean() if len(sacc_win) > 0 else np.nan,
            "blink_count": len(blink_win),
            "gaze_x_mean": np.nanmean(gx_win) if n_samples > 0 else np.nan,
            "gaze_y_mean": np.nanmean(gy_win) if n_samples > 0 else np.nan,
            "gaze_x_std": np.nanstd(gx_win) if n_samples > 0 else np.nan,
            "gaze_y_std": np.nanstd(gy_win) if n_samples > 0 else np.nan,
            "pupil_mean": np.nanmean(gp_win) if n_samples > 0 else np.nan,
            "valid_frac": valid_frac,
        })

    et_tr_df = pd.DataFrame(records).set_index("TR")
    filled = (et_tr_df["valid_frac"] > 0).sum()
    log.info("Aligned %d TRs; %d/%d TRs have ET samples; mean valid sample fraction %.3f.",
             n_trs, filled, n_trs, et_tr_df["valid_frac"].mean())
    return et_tr_df
