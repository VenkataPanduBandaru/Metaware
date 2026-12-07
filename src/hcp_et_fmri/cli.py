"""Command-line interface: ``hcp-et-fmri`` or ``python -m hcp_et_fmri``."""
from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import tempfile
from pathlib import Path

from . import sources
from .atlas import DEFAULT_NETWORK_SCHEME, NETWORK_SCHEMES
from .pipeline import SOURCE_FOLDER, SOURCE_S3, PipelineConfig, run_subjects

log = logging.getLogger("hcp_et_fmri")

SUBJECT_RE = re.compile(r"^\d+$")
GLASSER_FILE = "Q1-Q6_RelatedValidation210.CorticalAreas_dil_Final_Final_Areas_Group_Colors.32k_fs_LR.dlabel.nii"
YEO_FILE = "CIFTI2-RSN-networks.32k_fs_LR.dlabel.nii"


def _default_tmp_root() -> str:
    return os.environ.get("HCP_TMP_ROOT") or str(Path(tempfile.gettempdir()) / "hcp_tmp")


def parse_subjects(args, tmp_root: Path) -> list[str]:
    """Collect subject ids from ``--subjects``, ``--subjects-file`` and ``--discover`` (deduplicated, in order)."""
    ids = list(args.subjects or [])
    if args.subjects_file:
        for line in Path(args.subjects_file).read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0]
            ids += [t for t in re.split(r"[\s,]+", line) if t]
    if args.discover and tmp_root.is_dir():
        for p in tmp_root.iterdir():
            m = re.match(r"^(\d{6})", p.name)
            if m:
                ids.append(m.group(1))
    seen, out = set(), []
    for s in ids:
        if not SUBJECT_RE.match(s):
            log.error("ignoring invalid subject id %r", s)
            continue
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="hcp-et-fmri",
        description="HCP 7T movie: process each subject, keep the small outputs, delete the raw files.")
    p.add_argument("--subjects", nargs="+", metavar="ID", help="subject IDs")
    p.add_argument("--subjects-file", help="text file with IDs (whitespace/comma separated, # comments)")
    p.add_argument("--discover", action="store_true", help="also process every subject ID found in the ingest folder")
    p.add_argument("--tmp-root", default=_default_tmp_root(),
                   help="ingest/scratch folder, keep it outside cloud-synced folders "
                        "(default: $HCP_TMP_ROOT, else <system temp>/hcp_tmp)")
    p.add_argument("--source", choices=[SOURCE_FOLDER, SOURCE_S3], default=SOURCE_FOLDER,
                   help="folder = files already in --tmp-root (for example the 2025 BALSA release); "
                        "s3 = download HCP S1200 MOVIE1 from S3")
    p.add_argument("--aws-credentials", default=os.environ.get("AWS_SHARED_CREDENTIALS_FILE"),
                   help="AWS shared-credentials file (s3 source; default: $AWS_SHARED_CREDENTIALS_FILE, "
                        "else ~/.aws/credentials)")
    p.add_argument("--aws-profile", default=os.environ.get("HCP_AWS_PROFILE", "hcp"),
                   help="profile in that file (default: $HCP_AWS_PROFILE, else hcp)")
    p.add_argument("--s3-bucket", default=sources.DEFAULT_S3_BUCKET)
    p.add_argument("--s3-prefix", default=sources.DEFAULT_S3_PREFIX)
    p.add_argument("--s3-region", default=sources.DEFAULT_S3_REGION)
    p.add_argument("--out-root", help="output data folder (default ./data; with --source s3: ./data/S1200)")
    p.add_argument("--mapping-dir", default=str(Path("data") / "Mapping"),
                   help="folder with the Glasser and RSN dlabel files (default ./data/Mapping)")
    p.add_argument("--glasser", help="Glasser dlabel (default: file in mapping dir)")
    p.add_argument("--yeo", help="Yeo/RSN dlabel (default: file in mapping dir)")
    p.add_argument("--network-scheme", choices=sorted(NETWORK_SCHEMES), default=DEFAULT_NETWORK_SCHEME,
                   help="how Glasser parcels are grouped into networks (default glasser13)")
    p.add_argument("--manifest", help="manifest json (default <out-root>/hcp_manifest.json)")
    p.add_argument("--log-file", help="log file (default <out-root>/hcp_pipeline.log)")
    p.add_argument("--backup-dir", help="where overwritten outputs are saved (default <out-root>/_backup)")
    p.add_argument("--asc-pattern", default=sources.DEFAULT_ASC)
    p.add_argument("--summary-pattern", default=sources.DEFAULT_SUMMARY)
    p.add_argument("--bold-pattern", default=sources.DEFAULT_BOLD)
    p.add_argument("--tr", type=float, default=1.0, help="TR seconds for HRF (default 1.0)")
    p.add_argument("--force", action="store_true", help="reprocess subjects already marked done")
    p.add_argument("--keep-raw", action="store_true", help="do not delete raw files after success")
    p.add_argument("--keep-large", action="store_true", help="also keep samples_clean.csv and parcel_timeseries.csv")
    p.add_argument("--download-cmd", help="optional command run when a subject has no raw files; "
                   "placeholders {subject} {tmp}. Disabled by default. BALSA downloads need a website token.")
    return p


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):  # avoid cp1252 crashes on Windows consoles
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)

    out_root = Path(args.out_root) if args.out_root else (
        Path("data") / "S1200" if args.source == SOURCE_S3 else Path("data"))
    mdir = Path(args.mapping_dir)
    cfg = PipelineConfig(
        tmp_root=Path(args.tmp_root), out_root=out_root,
        glasser=Path(args.glasser) if args.glasser else mdir / GLASSER_FILE,
        yeo=Path(args.yeo) if args.yeo else mdir / YEO_FILE,
        source=args.source, backup_dir=Path(args.backup_dir) if args.backup_dir else None,
        tr=args.tr, asc_pattern=args.asc_pattern, summary_pattern=args.summary_pattern,
        bold_pattern=args.bold_pattern, keep_raw=args.keep_raw, keep_large=args.keep_large,
        force=args.force, download_cmd=args.download_cmd, network_scheme=args.network_scheme,
        aws_credentials=args.aws_credentials, aws_profile=args.aws_profile,
        s3_bucket=args.s3_bucket, s3_prefix=args.s3_prefix, s3_region=args.s3_region)
    manifest_path = Path(args.manifest) if args.manifest else cfg.out_root / "hcp_manifest.json"
    log_file = Path(args.log_file) if args.log_file else cfg.out_root / "hcp_pipeline.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log_file, encoding="utf-8")])

    # Raw-file deletion must never reach the working folder or the outputs
    for guard in (Path.cwd(), cfg.out_root):
        if sources.inside(guard, cfg.tmp_root):
            log.error("--tmp-root %s contains the working folder or output folder; refusing.", cfg.tmp_root)
            return 2
    if sources.inside(cfg.tmp_root, cfg.out_root):
        log.error("--tmp-root must not be inside the output data folder.")
        return 2

    subjects = parse_subjects(args, cfg.tmp_root)
    if not subjects:
        log.error("No subjects given (use --subjects, --subjects-file or --discover).")
        return 2
    for f in (cfg.glasser, cfg.yeo):
        if not f.is_file():
            log.error("Mapping file not found: %s", f)
            return 2

    run_subjects(subjects, cfg, manifest_path)
    return 0
