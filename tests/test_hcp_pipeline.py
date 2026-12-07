"""Synthetic tests for the source and pipeline helpers (no network, no real HCP data)."""
import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hcp_et_fmri import cli, pipeline, sources
from hcp_et_fmri.alignment import AlignmentError

try:
    from botocore.exceptions import ClientError
except ImportError:  # pragma: no cover
    ClientError = None


def _zip(path, members):
    with zipfile.ZipFile(path, "w") as zf:
        for n, d in members.items():
            zf.writestr(n, d)


def test_belongs_anchors_subject_id():
    assert sources.belongs("100610_7T_unproc.zip", "100610")
    assert sources.belongs("100610", "100610")
    assert not sources.belongs("x100610.zip", "100610")
    assert not sources.belongs("1006101_a.zip", "100610")


def test_md5_ok_and_mismatch(tmp_path):
    z = tmp_path / "a.zip"
    z.write_bytes(b"hello")
    assert sources.verify_md5(z) is None
    Path(str(z) + ".md5").write_text(hashlib.md5(b"hello").hexdigest() + "  a.zip")
    assert sources.verify_md5(z) is True
    z2 = tmp_path / "b.zip"
    z2.write_bytes(b"hello")
    Path(str(z2) + ".md5").write_text("0" * 32 + "  b.zip")
    assert sources.verify_md5(z2) is False


def test_locate_pattern_in_zip_and_dir(tmp_path):
    _zip(tmp_path / "100610_unproc.zip", {"100610/unproc/100610_7T_MOV1_eyetrack.asc": "x"})
    (tmp_path / "100610").mkdir()
    (tmp_path / "100610" / "100610_7T_MOV1_eyetrack_summary.csv").write_text("a")
    kind, ref = sources.locate(tmp_path, "100610", sources.DEFAULT_ASC)
    assert kind == "zip" and ref[1].endswith("MOV1_eyetrack.asc")
    kind, ref = sources.locate(tmp_path, "100610", sources.DEFAULT_SUMMARY)
    assert kind == "file"
    assert sources.locate(tmp_path, "100610", "*nothing*") is None
    assert sources.locate(tmp_path, "999999", sources.DEFAULT_ASC) is None


def test_backup_first_wins(tmp_path):
    dst_dir = tmp_path / "out" / "100610"
    dst_dir.mkdir(parents=True)
    dst = dst_dir / "f.csv"
    dst.write_text("old")
    src = tmp_path / "src.csv"
    src.write_text("new1")
    bk = tmp_path / "bk"
    pipeline.backup_and_copy(src, dst, bk, "100610")
    src.write_text("new2")
    pipeline.backup_and_copy(src, dst, bk, "100610")
    assert dst.read_text() == "new2"
    assert (bk / "100610" / "100610" / "f.csv").read_text() == "old"


def test_delete_raw_only_this_subject_inside_root(tmp_path):
    root = tmp_path / "ingest"
    root.mkdir()
    (root / "100610_a.zip").write_text("z")
    (root / "100610_a.zip.md5").write_text("m")
    (root / "100610").mkdir()
    (root / "100610" / "f").write_text("f")
    keep = [root / "1006101_a.zip", root / "x100610.zip", root / "114823_a.zip"]
    for k in keep:
        k.write_text("k")
    sources.delete_raw(root, "100610")
    assert all(k.exists() for k in keep)
    assert not (root / "100610_a.zip").exists() and not (root / "100610").exists()
    assert not (root / "100610_a.zip.md5").exists()
    assert root.exists()


# ---------------------------------------------------------------- S3 source (mocked, no network)
def test_s3_keys_exact():
    k = sources.s3_keys("HCP_1200", "100610")
    assert k["asc"] == ("HCP_1200/100610/unprocessed/7T/tfMRI_MOVIE1_AP/LINKED_DATA/EYETRACKER/"
                        "100610_7T_MOV1_eyetrack.asc")
    assert k["summary"].endswith("EYETRACKER/100610_7T_MOV1_eyetrack_summary.csv")
    assert k["bold"] == ("HCP_1200/100610/MNINonLinear/Results/tfMRI_MOVIE1_7T_AP/"
                         "tfMRI_MOVIE1_7T_AP_Atlas_MSMAll_hp2000_clean.dtseries.nii")


def test_s3_fetch_downloads_then_skips_existing(tmp_path, make_cfg, fake_s3_cls):
    objs = {k: b"x" * (i + 1) for i, k in enumerate(sources.s3_keys("HCP_1200", "100610").values())}
    fake = fake_s3_cls(objs)
    cfg = make_cfg(fake)
    paths = sources.s3_fetch(cfg, "100610", tmp_path / "100610" / "s3")
    assert set(paths) == {"asc", "summary", "bold"} and len(fake.downloads) == 3
    assert not list((tmp_path / "100610" / "s3").glob("*.part"))
    sources.s3_fetch(cfg, "100610", tmp_path / "100610" / "s3")
    assert len(fake.downloads) == 3  # already complete: no re-download


def test_s3_fetch_missing_subject_downloads_nothing(tmp_path, make_cfg, fake_s3_cls):
    keys = sources.s3_keys("HCP_1200", "200000")
    fake = fake_s3_cls({keys["bold"]: b"bold"})  # no eye-tracking
    with pytest.raises(sources.SubjectMissing) as e:
        sources.s3_fetch(make_cfg(fake), "200000", tmp_path / "200000" / "s3")
    assert "eye-tracking" in str(e.value) and fake.downloads == []


def test_s3_fetch_other_errors_propagate(tmp_path, make_cfg, fake_s3_cls):
    class Denied(fake_s3_cls):
        def head_object(self, Bucket, Key):
            raise ClientError({"Error": {"Code": "403", "Message": "denied"}}, "HeadObject")
    with pytest.raises(ClientError):
        sources.s3_fetch(make_cfg(Denied({})), "100610", tmp_path / "s")


def test_process_subject_s3_separate_output_and_deletes_raw(tmp_path, make_cfg, s3_client, stub_steps):
    cfg = make_cfg(s3_client, out_root=tmp_path / "out" / "S1200")
    entry = pipeline.process_subject("100610", cfg)
    assert entry["source"] == "s3" and entry["release"] == "S1200-s3"
    assert entry["bold_file"] == "tfMRI_MOVIE1_7T_AP_Atlas_MSMAll_hp2000_clean.dtseries.nii"
    assert (cfg.out_root / "fMRI" / "100610" / "et_bold_aligned.csv").is_file()
    assert not (cfg.tmp_root / "100610").exists()  # downloads deleted
    assert not (tmp_path / "out" / "fMRI").exists()  # nothing written to the 2025 location


def test_s3_run_keeps_other_manual_downloads(make_cfg, s3_client, stub_steps):
    cfg = make_cfg(s3_client)
    tmp = cfg.tmp_root
    (tmp / "100610").mkdir(parents=True)
    (tmp / "100610" / "other").write_text("balsa")
    (tmp / "100610_x.zip").write_bytes(b"zip")
    pipeline.process_subject("100610", cfg)
    assert not (tmp / "100610" / "s3").exists()
    assert (tmp / "100610" / "other").read_text() == "balsa"
    assert (tmp / "100610_x.zip").is_file()


def test_process_subject_s3_keep_raw(make_cfg, s3_client, stub_steps):
    cfg = make_cfg(s3_client, keep_raw=True)
    pipeline.process_subject("100610", cfg)
    assert (cfg.tmp_root / "100610" / "s3").is_dir()


def test_defaults_s3_out_root_unset_and_profile_hcp(monkeypatch):
    monkeypatch.delenv("HCP_AWS_PROFILE", raising=False)
    monkeypatch.delenv("AWS_SHARED_CREDENTIALS_FILE", raising=False)
    a = cli.build_parser().parse_args(["--source", "s3", "--subjects", "1"])
    assert a.aws_profile == "hcp" and a.aws_credentials is None
    assert a.out_root is None


def test_defaults_come_from_environment(monkeypatch):
    monkeypatch.setenv("HCP_AWS_PROFILE", "other")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "creds_file")
    monkeypatch.setenv("HCP_TMP_ROOT", "my_tmp")
    a = cli.build_parser().parse_args(["--subjects", "1"])
    assert (a.aws_profile, a.aws_credentials, a.tmp_root) == ("other", "creds_file", "my_tmp")


def test_s3_bold_trs_counts_tr_columns(make_cfg, s3_client, stub_steps):
    entry = pipeline.process_subject("100610", make_cfg(s3_client))  # stub: 2 networks x 3 TRs, ET 3 TRs
    assert entry["bold_trs"] == 3


def test_s3_tr_count_mismatch_raises(make_cfg, s3_client, stub_steps):
    stub_steps.et_trs = 2
    cfg = make_cfg(s3_client)
    with pytest.raises(AlignmentError, match="BOLD has 3 TRs but ET has 2"):
        pipeline.process_subject("100610", cfg)
    assert not cfg.out_root.exists()


def test_et_coverage_fraction_of_trs_with_valid_et():
    df = pd.DataFrame({"valid_frac": [1.0, np.nan, 0.5, np.nan]})
    assert pipeline.et_coverage(df) == 0.5
    assert pipeline.et_coverage(pd.DataFrame({"x": [1]})) is None


def test_process_subject_records_et_coverage_and_backfill(make_cfg, s3_client, stub_steps, monkeypatch):
    monkeypatch.setattr(pipeline.merge, "build_et_bold_aligned", lambda et_tr, net, tr=1.0: pd.DataFrame(
        {"blink_frequency": [1, 2, 3], "pupil_mean_blink_weighted": [1, 2, 3], "blink_count": [0, 1, 0],
         "valid_frac": [1.0, np.nan, 1.0]}))
    entry = pipeline.process_subject("100610", make_cfg(s3_client))
    assert entry["et_coverage"] == round(2 / 3, 4)
    old = {k: v for k, v in entry.items() if k != "et_coverage"}  # entry written before the field existed
    assert pipeline.backfill_et_coverage(old) and old["et_coverage"] == round(2 / 3, 4)
    assert not pipeline.backfill_et_coverage(old)  # already present
