"""Parse EyeLink ``.asc`` files (output of ``edf2asc``) into tidy tables.

Units: timestamps and durations are in milliseconds on the EyeLink clock,
gaze positions are in screen pixels, saccade ``peak_vel`` holds the ESACC amplitude field
(degrees, see the note in `parse_asc`) and pupil size is in the tracker's arbitrary area units.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# EyeLink writes "." for a coordinate the tracker could not measure (lost eye).
# The character class below lets such lines match; ``isnum`` then turns them into NaN.
_NUM = r"([-\d\.NaN]+)"
RE_EFIX = re.compile(rf"^EFIX\s+([LR])\s+(\d+)\s+(\d+)\s+(\d+)\s+{_NUM}\s+{_NUM}\s+{_NUM}")
RE_ESACC = re.compile(
    rf"^ESACC\s+([LR])\s+(\d+)\s+(\d+)\s+(\d+)\s+{_NUM}\s+{_NUM}\s+{_NUM}\s+{_NUM}\s+{_NUM}"
)
RE_EBLINK = re.compile(r"^EBLINK\s+([LR])\s+(\d+)\s+(\d+)\s+(\d+)")
RE_MSG = re.compile(r"^MSG\s+(\d+)\s+(.*)$")

_SAMPLE_COLUMNS = ["time", "lx", "ly", "lp", "rx", "ry", "rp", "gx", "gy", "gp"]


def isnum(x) -> bool:
    """Return True if ``x`` can be converted to float (``'.'`` and ``'abc'`` are not numbers)."""
    try:
        float(x)
        return True
    except (TypeError, ValueError):
        return False


def _to_float(text: str) -> float:
    return float(text) if isnum(text) else np.nan


def _parse_sample(parts: list[str]) -> dict | None:
    """Parse one sample line (already split on whitespace); None if it has too few numbers."""
    nums = [p for p in parts if isnum(p)]
    if len(nums) < 4:
        return None
    row = {c: np.nan for c in _SAMPLE_COLUMNS}
    row["time"] = float(nums[0])
    if len(nums) >= 7:
        # Binocular format: time lx ly lp rx ry rp
        row.update(lx=float(nums[1]), ly=float(nums[2]), lp=float(nums[3]),
                   rx=float(nums[4]), ry=float(nums[5]), rp=float(nums[6]))
    else:
        # Monocular format: time gx gy pupil
        row.update(gx=float(nums[1]), gy=float(nums[2]), gp=float(nums[3]))
    return row


def parse_asc(lines: Iterable[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Parse the lines of an EyeLink ``.asc`` file.

    Returns
    -------
    samples_df : columns time, lx, ly, lp, rx, ry, rp, gx, gy, gp. Sorted by time, duplicate
        timestamps dropped. ``gx/gy/gp`` are the monocular gaze, or the mean of both eyes when
        the file is binocular.
    events_df : one row per ``EFIX``/``ESACC``/``EBLINK`` line with a ``type`` column
        ('fixation', 'saccade', 'blink'), eye, start, end and dur (ms), plus
        gx, gy, pupil (fixation) or sx, sy, ex, ey, peak_vel (saccade).
    msgs_df : columns time, msg for every ``MSG`` line.
    """
    samples: list[dict] = []
    events: list[dict] = []
    msgs: list[dict] = []

    for raw in lines:
        line = raw.strip()
        if not line:
            continue

        m = RE_EFIX.match(line)
        if m:
            eye, start, end, dur, gx, gy, pup = m.groups()
            events.append({"type": "fixation", "eye": eye, "start": int(start), "end": int(end),
                           "dur": int(dur), "gx": _to_float(gx), "gy": _to_float(gy),
                           "pupil": _to_float(pup)})
            continue

        m = RE_ESACC.match(line)
        if m:
            # EyeLink ESACC fields are: eye start end dur sx sy ex ey ampl pk_vel. The pattern
            # captures up to ``ampl`` (the 9th field), which is stored as ``peak_vel``. Kept as is
            # so outputs stay identical to earlier runs; see README "Limitations".
            eye, start, end, dur, sx, sy, ex, ey, vel = m.groups()
            events.append({"type": "saccade", "eye": eye, "start": int(start), "end": int(end),
                           "dur": int(dur), "sx": _to_float(sx), "sy": _to_float(sy),
                           "ex": _to_float(ex), "ey": _to_float(ey), "peak_vel": _to_float(vel)})
            continue

        m = RE_EBLINK.match(line)
        if m:
            eye, start, end, dur = m.groups()
            events.append({"type": "blink", "eye": eye, "start": int(start), "end": int(end),
                           "dur": int(dur)})
            continue

        m = RE_MSG.match(line)
        if m:
            t, msg = m.groups()
            msgs.append({"time": int(t), "msg": msg})
            continue

        parts = line.split()
        if parts and isnum(parts[0]):
            row = _parse_sample(parts)
            if row is not None:
                samples.append(row)

    samples_df = pd.DataFrame(samples)
    events_df = pd.DataFrame(events)
    msgs_df = pd.DataFrame(msgs)

    samples_df = samples_df.sort_values("time").drop_duplicates(subset=["time"])
    if samples_df["gx"].isna().all():  # binocular file: composite gaze = mean of both eyes
        samples_df["gx"] = samples_df[["lx", "rx"]].mean(axis=1, skipna=True)
        samples_df["gy"] = samples_df[["ly", "ry"]].mean(axis=1, skipna=True)
        samples_df["gp"] = samples_df[["lp", "rp"]].mean(axis=1, skipna=True)
    return samples_df, events_df, msgs_df


def et_process(input_path, output_dir):
    """Parse an ``.asc`` file and write ``samples_clean.csv``, ``events_clean.csv``, ``messages.csv``.

    Parameters
    ----------
    input_path : path to the EyeLink ``.asc`` file.
    output_dir : folder for the three CSV files (created if missing; parent must exist).

    Returns
    -------
    (samples_df, events_df, msgs_df) as described in :func:`parse_asc`.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    with open(input_path, "r", encoding="utf-8", errors="ignore") as f:
        samples_df, events_df, msgs_df = parse_asc(f.readlines())

    samples_df.to_csv(output_dir / "samples_clean.csv", index=False)
    events_df.to_csv(output_dir / "events_clean.csv", index=False)
    msgs_df.to_csv(output_dir / "messages.csv", index=False)
    log.info("ET preprocessing complete; files saved in %s", output_dir)
    return samples_df, events_df, msgs_df
