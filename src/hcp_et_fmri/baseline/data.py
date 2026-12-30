"""Subject selection and loading for the baseline model."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

EXCLUDED_SUBJECTS = ("126426", "130518", "131217", "146735", "193845")

ET_PREDICTORS = (
    "fix_count", "fix_dur_mean_ms", "fix_dur_total_ms", "sacc_count", "sacc_vel_mean",
    "blink_count", "gaze_x_mean", "gaze_y_mean", "gaze_x_std", "gaze_y_std", "pupil_mean",
)
DERIVED_COLUMNS = ("blink_frequency", "pupil_mean_blink_weighted")
QC_COLUMNS = ("valid_frac",)
NETWORK_COLUMNS = (
    "Auditory", "Cingulo-Opercular", "Default Mode", "Dorsal Attention", "Frontoparietal",
    "Language", "Orbito-Affective", "Posterior Multimodal", "Premotor", "Primary Visual",
    "Secondary Visual", "Somatomotor", "Ventral Multimodal",
)
MANIFEST_NAME = "hcp_manifest.json"


def load_manifest(data_root) -> dict:
    with open(Path(data_root) / MANIFEST_NAME, encoding="utf-8") as fh:
        return json.load(fh)


def select_subjects(manifest: dict, threshold: float) -> tuple[list[str], pd.DataFrame]:
    """Return (ordered included ids, table of every rejected id with its reason).

    A subject is kept when status is ``done``, ``et_coverage >= threshold`` (inclusive), it is not
    one of the known broken ids and its aligned table has more than one row equal to ``bold_trs``.
    """
    kept: list[str] = []
    rejected: list[dict] = []
    for sid in sorted(manifest, key=str):
        rec = manifest[sid] or {}
        reason = None
        if str(sid) in EXCLUDED_SUBJECTS:
            reason = "known broken subject"
        elif rec.get("status") != "done":
            reason = f"status={rec.get('status')!r}"
        elif rec.get("et_coverage") is None:
            reason = "missing et_coverage"
        elif float(rec["et_coverage"]) < threshold:
            reason = f"et_coverage {float(rec['et_coverage']):.3f} < {threshold:g}"
        else:
            shape = rec.get("aligned_shape")
            rows = shape[0] if shape else None
            if not rows or rows <= 1:
                reason = f"aligned_shape rows={rows}"
            elif rec.get("bold_trs") is not None and rows != rec["bold_trs"]:
                reason = f"aligned rows {rows} != bold_trs {rec['bold_trs']}"
        if reason is None:
            kept.append(str(sid))
        else:
            rejected.append({"subject": str(sid), "reason": reason})
    return kept, pd.DataFrame(rejected, columns=["subject", "reason"])


def load_subject(data_root, subject_id: str) -> pd.DataFrame:
    """Read ``fMRI/<id>/et_bold_aligned.csv`` (ET columns are already HRF-convolved)."""
    path = Path(data_root) / "fMRI" / str(subject_id) / "et_bold_aligned.csv"
    df = pd.read_csv(path, index_col=0)
    missing = [c for c in (*ET_PREDICTORS, *NETWORK_COLUMNS) if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} of subject {subject_id} lacks columns: {missing}")
    return df
