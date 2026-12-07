"""Per-subject processing, output verification and the run manifest.

For each subject: get the raw files (local folder or S3) -> parse the eye-tracking recording and
compute metrics -> extract parcel/network BOLD time series -> align eye tracking to TRs, apply the
HRF and merge (``et_bold_aligned.csv``) -> check the TR counts -> copy the small outputs to the
output folder -> verify them -> delete that subject's raw files.
"""
from __future__ import annotations

import json
import logging
import shutil
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import alignment, cifti, et_metrics, eyelink, merge, sources
from .alignment import AlignmentError
from .atlas import DEFAULT_NETWORK_SCHEME, NETWORK_SCHEMES
from .sources import SubjectMissing

log = logging.getLogger(__name__)

SOURCE_FOLDER, SOURCE_S3 = "folder", "s3"
RELEASE_FOLDER, RELEASE_S3 = "2025-balsa", "S1200-s3"

ET_KEEP = ["events_clean.csv", "messages.csv", "et_metrics.csv"]
ET_LARGE = ["samples_clean.csv"]
FMRI_KEEP = ["network_timeseries.csv", "parcel_metadata.csv", "et_bold_aligned.csv"]
FMRI_LARGE = ["parcel_timeseries.csv"]


@dataclass
class PipelineConfig:
    """Settings for one run. Every field matches a command-line option (see ``--help``)."""

    tmp_root: Path                       # ingest folder (folder source) and scratch space
    out_root: Path                       # output folder; ET/<id> and fMRI/<id> are created below it
    glasser: Path                        # Glasser dlabel file
    yeo: Path                            # RSN/Yeo dlabel file
    source: str = SOURCE_FOLDER          # "folder" or "s3"
    backup_dir: Path | None = None       # where overwritten outputs are saved (first backup wins)
    tr: float = 1.0                      # TR in seconds, used for the HRF
    asc_pattern: str = sources.DEFAULT_ASC
    summary_pattern: str = sources.DEFAULT_SUMMARY
    bold_pattern: str = sources.DEFAULT_BOLD
    keep_raw: bool = False               # keep raw files after success
    keep_large: bool = False             # also keep samples_clean.csv and parcel_timeseries.csv
    force: bool = False                  # reprocess subjects already marked done
    download_cmd: str | None = None      # optional folder-source download hook
    network_scheme: str = DEFAULT_NETWORK_SCHEME
    aws_credentials: str | None = None   # shared-credentials file (None = boto3 default lookup)
    aws_profile: str = "hcp"
    s3_bucket: str = sources.DEFAULT_S3_BUCKET
    s3_prefix: str = sources.DEFAULT_S3_PREFIX
    s3_region: str = sources.DEFAULT_S3_REGION
    s3_client: object = None             # inject a ready client (tests); created on demand otherwise

    def __post_init__(self):
        self.tmp_root = Path(self.tmp_root)
        self.out_root = Path(self.out_root)
        if self.backup_dir is None:
            self.backup_dir = self.out_root / "_backup"
        self.backup_dir = Path(self.backup_dir)


# ---------------------------------------------------------------- manifest
def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load_manifest(path: Path) -> dict:
    """Read the manifest json; an unreadable file is copied aside (``.corrupt.json``) and ignored."""
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            bad = path.with_suffix(".corrupt.json")
            shutil.copy2(path, bad)
            log.warning("Manifest unreadable; copied to %s and starting fresh", bad)
    return {}


def save_manifest(path: Path, manifest: dict, retries: int = 5, wait: float = 1.0) -> None:
    """Write the manifest atomically. Retries the final rename if a sync client holds a lock on the file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    for attempt in range(retries):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(wait)


# ---------------------------------------------------------------- checks and outputs
def check_tr_counts(n_et_trs: int, n_bold_trs: int) -> None:
    """Raise :class:`AlignmentError` if the ET and BOLD TR counts differ."""
    if n_et_trs != n_bold_trs:
        raise AlignmentError(f"BOLD has {n_bold_trs} TRs but ET has {n_et_trs}")


def backup_and_copy(src, dst, backup_root, subj) -> None:
    """Copy ``src`` to ``dst``; an existing ``dst`` is first saved under ``backup_root`` (first backup wins)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        b = Path(backup_root) / subj / dst.parent.name / dst.name
        if not b.exists():
            b.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dst, b)
            log.info("backed up existing %s -> %s", dst, b)
    shutil.copy2(src, dst)


def verify_outputs(files, aligned_csv):
    """Check every file exists and is non-empty and that ``et_bold_aligned.csv`` has rows and the derived columns.

    Returns the shape of ``et_bold_aligned.csv``.
    """
    for f in files:
        if not f.is_file() or f.stat().st_size == 0:
            raise RuntimeError(f"Output missing or empty: {f}")
    df = pd.read_csv(aligned_csv, index_col=0)
    if len(df) == 0:
        raise RuntimeError("et_bold_aligned.csv has no rows")
    for c in ("blink_frequency", "pupil_mean_blink_weighted", "blink_count"):
        if c not in df.columns:
            raise RuntimeError(f"et_bold_aligned.csv missing column {c}")
    if df.dropna(axis=1, how="all").shape[1] != df.shape[1]:
        empty = [c for c in df.columns if df[c].isna().all()]
        log.warning("all-NaN columns in et_bold_aligned.csv: %s", empty)
    return df.shape


def et_coverage(aligned_df: pd.DataFrame):
    """Fraction of TRs with at least one valid ET sample (``valid_frac`` > 0), or None if unavailable.

    HCP 7T eye tracking is often lost for part of a scan; use this to filter subjects.
    """
    if "valid_frac" not in aligned_df.columns or len(aligned_df) == 0:
        return None
    return round(float((aligned_df["valid_frac"].fillna(0) > 0).mean()), 4)


def backfill_et_coverage(entry: dict) -> bool:
    """Add ``et_coverage`` to a 'done' manifest entry written before that field existed."""
    if "et_coverage" in entry:
        return False
    aligned = [p for p in entry.get("outputs", []) if Path(p).name == "et_bold_aligned.csv"]
    if not aligned or not Path(aligned[0]).is_file():
        return False
    entry["et_coverage"] = et_coverage(pd.read_csv(aligned[0], index_col=0))
    return True


# ---------------------------------------------------------------- per subject
def _get_raw_files(subj: str, cfg: PipelineConfig, work: Path):
    """Return ``(asc, summary, bold, release)`` paths for the subject from the configured source."""
    if cfg.source == SOURCE_S3:
        paths = sources.s3_fetch(cfg, subj, cfg.tmp_root / subj / "s3")
        return paths["asc"], paths["summary"], paths["bold"], RELEASE_S3

    patterns = (("asc", cfg.asc_pattern), ("summary", cfg.summary_pattern), ("bold", cfg.bold_pattern))
    hits = {k: sources.locate(cfg.tmp_root, subj, p) for k, p in patterns}
    if not any(hits.values()) and cfg.download_cmd:
        sources.run_download_hook(cfg.download_cmd, subj, cfg.tmp_root)
        hits = {k: sources.locate(cfg.tmp_root, subj, p) for k, p in patterns}
    absent = [k for k, v in hits.items() if v is None]
    if absent:
        raise SubjectMissing(f"not found in {cfg.tmp_root}: {', '.join(absent)}")
    asc, summary, bold = (sources.materialize(hits[k], work, cfg.tmp_root, subj)
                          for k in ("asc", "summary", "bold"))
    return asc, summary, bold, RELEASE_FOLDER


def process_subject(subj: str, cfg: PipelineConfig) -> dict:
    """Process one subject and return its manifest fields.

    Raises :class:`AlignmentError` (and writes nothing to ``cfg.out_root``) when the ET recording
    has no usable TR markers or, for the S3 source, when its TR count differs from the BOLD run.
    """
    network_map = NETWORK_SCHEMES[cfg.network_scheme]
    tmp_root = cfg.tmp_root
    work = tmp_root / "_work" / subj
    if work.exists():
        shutil.rmtree(work)
    et_work, fm_work = work / "et", work / "fmri"
    et_work.mkdir(parents=True)
    fm_work.mkdir(parents=True)

    try:
        asc, summary, bold, release = _get_raw_files(subj, cfg, work)

        # Eye tracking: parse, metrics
        samples_df, events_df, msgs_df = eyelink.et_process(asc, et_work)
        et_metrics.et_process_metrics(samples_df, events_df).to_csv(et_work / "et_metrics.csv", index=False)
        shutil.copy2(summary, et_work / f"{subj}_7T_MOV1_eyetrack_summary.csv")

        # BOLD: parcel and network time series
        cifti.extract_fmri(bold, cfg.glasser, cfg.yeo, outdir=fm_work, network_map=network_map)

        # Align ET to TRs, then HRF + merge. Inputs are re-read from csv so results do not depend
        # on in-memory dtypes.
        samples_df = pd.read_csv(et_work / "samples_clean.csv")
        events_df = pd.read_csv(et_work / "events_clean.csv")
        msgs_df = pd.read_csv(et_work / "messages.csv")
        et_tr_df = alignment.align_et_to_tr(samples_df, events_df, summary, msgs_df=msgs_df)
        net_df = pd.read_csv(fm_work / "network_timeseries.csv", index_col=0)
        n_bold_trs = net_df.shape[1]
        if cfg.source == SOURCE_S3:
            # S1200 files hold the MOVIE1 run only, so both counts must match. The 2025 folder
            # release has all movie runs concatenated, so a longer BOLD is expected there.
            check_tr_counts(len(et_tr_df), n_bold_trs)
        elif n_bold_trs != len(et_tr_df):
            log.warning("%s: BOLD has %d TRs but ET has %d", subj, n_bold_trs, len(et_tr_df))
        combined = merge.build_et_bold_aligned(et_tr_df, net_df, tr=cfg.tr)
        combined.to_csv(fm_work / "et_bold_aligned.csv")

        # Copy the small outputs into the output folder (only reached when alignment succeeded)
        et_files = ET_KEEP + [f"{subj}_7T_MOV1_eyetrack_summary.csv"] + (ET_LARGE if cfg.keep_large else [])
        fm_files = FMRI_KEEP + (FMRI_LARGE if cfg.keep_large else [])
        et_dest, fm_dest = cfg.out_root / "ET" / subj, cfg.out_root / "fMRI" / subj
        written = []
        for name in et_files:
            backup_and_copy(et_work / name, et_dest / name, cfg.backup_dir, subj)
            written.append(et_dest / name)
        for name in fm_files:
            backup_and_copy(fm_work / name, fm_dest / name, cfg.backup_dir, subj)
            written.append(fm_dest / name)

        shape = verify_outputs(written, fm_dest / "et_bold_aligned.csv")
        coverage = et_coverage(combined)
        log.info("%s: outputs verified, et_bold_aligned shape %s, et_coverage %s", subj, shape, coverage)

        deleted = []
        if not cfg.keep_raw:
            deleted = (sources.delete_s3_download(tmp_root, subj) if cfg.source == SOURCE_S3
                       else sources.delete_raw(tmp_root, subj))
        return {"outputs": [str(p) for p in written], "aligned_shape": list(shape),
                "et_coverage": coverage, "raw_deleted": deleted, "source": cfg.source,
                "release": release, "bold_file": bold.name, "bold_trs": n_bold_trs}
    finally:
        shutil.rmtree(work, ignore_errors=True)
        try:
            (tmp_root / "_work").rmdir()
        except OSError:
            pass


def run_subjects(subjects, cfg: PipelineConfig, manifest_path: Path) -> dict:
    """Process each subject, record status in the manifest and keep going after a failure.

    Subjects already ``done`` are skipped unless ``cfg.force``. Returns the counts of
    done / skipped / failed / missing subjects.
    """
    import traceback

    manifest = load_manifest(manifest_path)
    counts = {"done": 0, "skipped": 0, "failed": 0, "missing": 0}
    for subj in subjects:
        if manifest.get(subj, {}).get("status") == "done" and not cfg.force:
            log.info("%s: already done, skipping", subj)
            if backfill_et_coverage(manifest[subj]):
                log.info("%s: recorded et_coverage %s", subj, manifest[subj]["et_coverage"])
                save_manifest(manifest_path, manifest)
            counts["skipped"] += 1
            continue
        log.info("%s: starting", subj)
        entry = {"status": "running", "started": now()}
        try:
            entry.update(process_subject(subj, cfg))
            entry.update(status="done", error=None)
            counts["done"] += 1
        except SubjectMissing as e:
            log.warning("%s: missing - %s", subj, e)
            entry.update(status="missing", error=str(e))
            counts["missing"] += 1
        except Exception as e:  # keep looping on any per-subject failure
            log.error("%s: FAILED - %s\n%s", subj, e, traceback.format_exc())
            entry.update(status="failed", error=f"{type(e).__name__}: {e}")
            counts["failed"] += 1
        entry["finished"] = now()
        manifest[subj] = entry
        save_manifest(manifest_path, manifest)
    log.info("summary: %s", counts)
    return counts
