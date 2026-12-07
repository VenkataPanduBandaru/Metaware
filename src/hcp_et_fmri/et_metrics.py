"""Whole-recording eye-tracking summary metrics."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def et_process_metrics(samples_df: pd.DataFrame, events_df: pd.DataFrame) -> pd.DataFrame:
    """Compute whole-recording eye-tracking metrics.

    Parameters
    ----------
    samples_df : output of :func:`hcp_et_fmri.eyelink.parse_asc` (needs ``time``, ``gx``, ``gy``
        and any of ``gp``/``lp``/``rp``; time in ms, gaze in pixels).
    events_df : fixation/saccade/blink events from the same call (durations in ms,
        ``peak_vel`` as stored by the parser: the ESACC amplitude field, in degrees).

    Returns
    -------
    One-row DataFrame with: total_fixation_duration_sec, average_fixation_duration_ms,
    total_blinks, blink_rate_per_min, blink_mean_duration_ms, blink_median_duration_ms,
    total_saccades, saccade_frequency_per_min, mean_saccadic_velocity,
    max_saccadic_velocity (both from ``peak_vel``), gaze_stability_rms (pixels), pupil_baseline.
    """
    # Fixations (durations are in ms)
    fixations = events_df[events_df["type"] == "fixation"]
    total_fixation_duration_sec = fixations["dur"].sum() / 1000
    average_fixation_duration_ms = fixations["dur"].mean()

    # Recording length in minutes, from first to last sample
    blinks = events_df[events_df["type"] == "blink"]
    total_blinks = len(blinks)
    if not samples_df.empty:
        total_time_ms = samples_df["time"].iloc[-1] - samples_df["time"].iloc[0]
        total_time_min = (total_time_ms / 1000) / 60
    else:
        total_time_min = 0

    blink_rate_per_min = total_blinks / total_time_min if total_time_min > 0 else np.nan

    saccades = events_df[events_df["type"] == "saccade"]
    total_saccades = len(saccades)
    saccade_frequency_per_min = total_saccades / total_time_min if total_time_min > 0 else np.nan

    mean_saccadic_velocity = saccades["peak_vel"].mean()
    max_saccadic_velocity = saccades["peak_vel"].max()

    # Gaze stability: RMS deviation from the mean position, x and y combined
    gx = samples_df["gx"]
    gy = samples_df["gy"]
    gaze_rms_x = np.sqrt(np.mean((gx - gx.mean()) ** 2))
    gaze_rms_y = np.sqrt(np.mean((gy - gy.mean()) ** 2))
    gaze_stability_rms = np.sqrt(gaze_rms_x ** 2 + gaze_rms_y ** 2)

    # Pupil baseline: mean over whichever of gp/lp/rp exist
    pupil_cols = [c for c in samples_df.columns if c in ["gp", "lp", "rp"]]
    if pupil_cols:
        pupil_baseline = samples_df[pupil_cols].mean(axis=1).mean()
    else:
        pupil_baseline = np.nan

    blink_mean_duration = blinks["dur"].mean()
    blink_median_duration = blinks["dur"].median()

    log.info("Fixations: total %.2f s, mean %.1f ms", total_fixation_duration_sec,
             average_fixation_duration_ms)
    log.info("Blinks: total %d, rate %.2f/min, mean %.1f ms, median %.1f ms", total_blinks,
             blink_rate_per_min, blink_mean_duration, blink_median_duration)
    log.info("Saccades: total %d, %.2f/min, mean peak_vel %.2f, max %.2f",
             total_saccades, saccade_frequency_per_min, mean_saccadic_velocity,
             max_saccadic_velocity)
    log.info("Gaze stability RMS %.2f px, pupil baseline %.1f", gaze_stability_rms, pupil_baseline)

    return pd.DataFrame({
        "total_fixation_duration_sec": [total_fixation_duration_sec],
        "average_fixation_duration_ms": [average_fixation_duration_ms],
        "total_blinks": [total_blinks],
        "blink_rate_per_min": [blink_rate_per_min],
        "blink_mean_duration_ms": [blink_mean_duration],
        "blink_median_duration_ms": [blink_median_duration],
        "total_saccades": [total_saccades],
        "saccade_frequency_per_min": [saccade_frequency_per_min],
        "mean_saccadic_velocity": [mean_saccadic_velocity],
        "max_saccadic_velocity": [max_saccadic_velocity],
        "gaze_stability_rms": [gaze_stability_rms],
        "pupil_baseline": [pupil_baseline],
    })
