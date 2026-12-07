"""Where the raw HCP files come from: a local ingest folder, or the HCP S1200 S3 bucket.

Folder source
    Files you downloaded yourself (for example the HCP-YA 2025 release from BALSA) placed in an
    ingest folder, either as ``.zip`` files (optionally with ``.md5``) or as extracted folders.
    Names must start with the subject id (``100610_...`` or ``100610/``).

S3 source
    The HCP S1200 release in the ``hcp-openaccess`` bucket. Needs your own HCP AWS access.
    Only the 7T MOVIE1 run (AP phase encoding) is read.
"""
from __future__ import annotations

import fnmatch
import hashlib
import logging
import re
import shlex
import shutil
import subprocess
import zipfile
from pathlib import Path

log = logging.getLogger(__name__)

DEFAULT_ASC = "*MOV1*eyetrack.asc"
DEFAULT_SUMMARY = "*MOV1*eyetrack_summary.csv"
DEFAULT_BOLD = "*tfMRI_MOVIE_7T_Atlas_MSMAll_hp2000_clean_rclean_tclean.dtseries.nii"

DEFAULT_S3_BUCKET = "hcp-openaccess"
DEFAULT_S3_PREFIX = "HCP_1200"
DEFAULT_S3_REGION = "us-east-1"

_MD5_OK: set[str] = set()  # paths already checksum-verified in this run


class SubjectMissing(Exception):
    """Required raw files are not available for this subject."""


# ---------------------------------------------------------------- shared helpers
def inside(path, root) -> bool:
    """True if ``path`` is ``root`` or lies below it."""
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False


def md5_of(path, chunk: int = 1 << 22) -> str:
    """MD5 hex digest of a file."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def verify_md5(path):
    """Check ``path`` against a sibling ``<path>.md5`` file. Returns True/False, or None if there is none."""
    md5_file = Path(str(path) + ".md5")
    if not md5_file.is_file():
        return None
    if str(path) in _MD5_OK:
        return True
    text = md5_file.read_text(encoding="utf-8", errors="ignore").strip()
    m = re.search(r"\b([0-9a-fA-F]{32})\b", text)
    if not m:
        raise ValueError(f"Unparseable md5 file: {md5_file}")
    ok = md5_of(path).lower() == m.group(1).lower()
    log.info("md5 %s: %s", "OK" if ok else "MISMATCH", Path(path).name)
    if ok:
        _MD5_OK.add(str(path))
    return ok


# ---------------------------------------------------------------- folder source
def belongs(name: str, subj: str) -> bool:
    """True if a file/folder name starts with the subject id (not as part of a longer number)."""
    return re.match(rf"^{re.escape(subj)}(?!\d)", name) is not None


def find_sources(tmp_root, subj):
    """Return ``(zips, dirs)`` that belong to the subject inside the ingest folder."""
    zips, dirs = [], []
    tmp_root = Path(tmp_root)
    if not tmp_root.is_dir():
        return zips, dirs
    for p in sorted(tmp_root.iterdir()):
        if not belongs(p.name, subj):
            continue
        if p.is_dir() and p.name != "_work":
            dirs.append(p)
        elif p.is_file() and p.suffix.lower() == ".zip":
            zips.append(p)
    for d in list(dirs):
        zips.extend(sorted(d.rglob("*.zip")))
    return zips, dirs


def _basename(name: str) -> str:
    return name.replace("\\", "/").rsplit("/", 1)[-1]


def locate(tmp_root, subj, pattern):
    """Find one file matching ``pattern`` (fnmatch on the file name).

    Returns ``('file', Path)``, ``('zip', (zip Path, member name))`` or None.
    """
    zips, dirs = find_sources(tmp_root, subj)
    hits = []
    for d in dirs:
        for p in d.rglob("*"):
            if p.is_file() and fnmatch.fnmatch(p.name, pattern):
                hits.append(("file", p))
    for z in zips:
        try:
            with zipfile.ZipFile(z) as zf:
                for n in zf.namelist():
                    if not n.endswith("/") and fnmatch.fnmatch(_basename(n), pattern):
                        hits.append(("zip", (z, n)))
        except zipfile.BadZipFile:
            raise RuntimeError(f"Corrupt or incomplete zip: {z}")
    if not hits:
        return None
    if len(hits) > 1:
        log.warning("%s: %d matches for %r, using first: %s", subj, len(hits), pattern, hits[0][1])
    return hits[0]


def materialize(hit, work_dir, tmp_root, subj) -> Path:
    """Return a Path for a :func:`locate` hit, extracting only that member from a zip.

    The md5 is verified where an ``.md5`` file exists. (``tmp_root`` and ``subj`` are unused,
    kept for call-site compatibility.)
    """
    kind, ref = hit
    if kind == "file":
        if verify_md5(ref) is False:
            raise RuntimeError(f"md5 mismatch: {ref}")
        return ref
    zpath, member = ref
    if verify_md5(zpath) is False:
        raise RuntimeError(f"md5 mismatch: {zpath}")
    out = work_dir / _basename(member)
    with zipfile.ZipFile(zpath) as zf, zf.open(member) as src, open(out, "wb") as dst:
        shutil.copyfileobj(src, dst, 1 << 22)
    log.info("extracted %s from %s", _basename(member), zpath.name)
    return out


def run_download_hook(template: str, subj: str, tmp_root) -> None:
    """Run an optional user-supplied command (no shell). Placeholders: ``{subject}``, ``{tmp}``."""
    cmd = [a.format(subject=subj, tmp=str(tmp_root)) for a in shlex.split(template, posix=False)]
    log.info("%s: running download hook (%s)", subj, Path(cmd[0]).name)
    r = subprocess.run(cmd, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"download hook exited with {r.returncode}")


def delete_raw(tmp_root, subj):
    """Delete this subject's raw sources (zips, ``.md5``, extracted dirs) inside the ingest folder only."""
    zips, dirs = find_sources(tmp_root, subj)
    targets = set(dirs)
    for z in zips:
        targets.add(z)
        targets.add(Path(str(z) + ".md5"))
    for p in sorted(Path(tmp_root).glob("*.md5")):
        if belongs(p.name, subj):
            targets.add(p)
    removed = []
    for t in sorted(targets):
        if not inside(t, tmp_root) or Path(t).resolve() == Path(tmp_root).resolve():
            log.error("refusing to delete outside ingest folder: %s", t)
            continue
        if t.is_dir():
            shutil.rmtree(t)
        elif t.exists():
            t.unlink()
        else:
            continue
        removed.append(str(t))
    log.info("%s: deleted %d raw item(s)", subj, len(removed))
    return removed


# ---------------------------------------------------------------- S3 source (HCP S1200, MOVIE1 only)
def s3_keys(prefix: str, subj: str) -> dict:
    """Exact S3 keys of the three files needed (``asc``, ``summary``, ``bold``)."""
    base = f"{prefix.strip('/')}/{subj}"
    et_dir = f"{base}/unprocessed/7T/tfMRI_MOVIE1_AP/LINKED_DATA/EYETRACKER"
    bold = "tfMRI_MOVIE1_7T_AP_Atlas_MSMAll_hp2000_clean.dtseries.nii"
    return {
        "asc": f"{et_dir}/{subj}_7T_MOV1_eyetrack.asc",
        "summary": f"{et_dir}/{subj}_7T_MOV1_eyetrack_summary.csv",
        "bold": f"{base}/MNINonLinear/Results/tfMRI_MOVIE1_7T_AP/{bold}",
    }


def make_s3_client(cfg):
    """boto3 S3 client from a shared-credentials file and profile.

    If ``cfg.aws_credentials`` is set, that file is used (it must exist); otherwise boto3's
    default lookup applies (``~/.aws/credentials``, ``AWS_SHARED_CREDENTIALS_FILE``,
    environment variables). Key values are never read or logged here.
    """
    import boto3
    import botocore.session
    from botocore.config import Config

    bsession = botocore.session.Session(profile=cfg.aws_profile)
    if cfg.aws_credentials:
        creds = Path(cfg.aws_credentials)
        if not creds.is_file():
            raise RuntimeError(f"AWS credentials file not found: {creds}")
        bsession.set_config_variable("credentials_file", str(creds))
    session = boto3.Session(botocore_session=bsession)
    return session.client("s3", region_name=cfg.s3_region, config=Config(retries={"max_attempts": 5}))


def s3_fetch(cfg, subj: str, dest: Path) -> dict:
    """Download this subject's three files into ``dest`` and return ``{'asc','summary','bold': Path}``.

    Existing complete files are reused. Raises :class:`SubjectMissing` (with the reason) if any
    key is absent, before anything large is downloaded.
    """
    from botocore.exceptions import ClientError

    client = getattr(cfg, "s3_client", None)
    if client is None:
        client = cfg.s3_client = make_s3_client(cfg)
    keys = s3_keys(cfg.s3_prefix, subj)
    sizes, absent = {}, []
    for k, key in keys.items():  # check everything first so missing subjects cost no big download
        try:
            sizes[k] = client.head_object(Bucket=cfg.s3_bucket, Key=key)["ContentLength"]
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                absent.append(k)
            else:
                raise
    if absent:
        what = {"asc": "7T MOVIE1 eye-tracking .asc", "summary": "7T MOVIE1 eye-tracking summary csv",
                "bold": "7T MOVIE1 preprocessed dtseries"}
        raise SubjectMissing(f"not in s3://{cfg.s3_bucket}/{cfg.s3_prefix}/{subj}: "
                             + ", ".join(what[a] for a in absent)
                             + " (subject has no 7T movie data or no usable eye-tracking)")
    dest.mkdir(parents=True, exist_ok=True)
    paths = {}
    for k, key in keys.items():
        target = dest / key.rsplit("/", 1)[-1]
        if not (target.is_file() and target.stat().st_size == sizes[k]):
            part = target.with_name(target.name + ".part")
            log.info("%s: downloading %s (%.1f MB)", subj, target.name, sizes[k] / 1e6)
            client.download_file(cfg.s3_bucket, key, str(part))
            if part.stat().st_size != sizes[k]:
                raise RuntimeError(f"size mismatch downloading {key}")
            part.replace(target)
        paths[k] = target
    return paths


def delete_s3_download(tmp_root, subj):
    """Delete only what the S3 source downloaded (``tmp_root/<id>/s3``); other ``<id>`` files stay."""
    s3_dir = Path(tmp_root) / subj / "s3"
    removed = []
    if s3_dir.is_dir() and inside(s3_dir, tmp_root) and s3_dir.resolve() != Path(tmp_root).resolve():
        shutil.rmtree(s3_dir)
        removed.append(str(s3_dir))
        try:
            s3_dir.parent.rmdir()  # only if now empty
        except OSError:
            pass
    return removed
