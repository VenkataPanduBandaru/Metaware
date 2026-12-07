"""A subject whose ET and BOLD TR counts differ must be marked failed, not done."""
import json
import logging

import pandas as pd

from hcp_et_fmri import pipeline, sources


def _run(cfg, subjects=("100610",)):
    manifest = cfg.out_root.parent / "manifest.json"
    counts = pipeline.run_subjects(list(subjects), cfg, manifest)
    return counts, json.loads(manifest.read_text(encoding="utf-8"))


def test_one_et_tr_against_many_bold_trs_is_failed(make_cfg, s3_client, stub_steps):
    stub_steps.et_trs, stub_steps.bold_trs = 1, 5
    cfg = make_cfg(s3_client)
    counts, manifest = _run(cfg)
    entry = manifest["100610"]
    assert counts["failed"] == 1 and counts["done"] == 0
    assert entry["status"] == "failed"
    assert "AlignmentError" in entry["error"] and "BOLD has 5 TRs but ET has 1" in entry["error"]
    assert "et_coverage" not in entry and "aligned_shape" not in entry
    assert not list(cfg.out_root.rglob("et_bold_aligned.csv"))  # nothing written to the output folder
    assert (cfg.tmp_root / "100610" / "s3").is_dir()  # raw files kept for inspection


def test_matching_counts_is_done(make_cfg, s3_client, stub_steps):
    cfg = make_cfg(s3_client)
    counts, manifest = _run(cfg)
    assert counts["done"] == 1 and manifest["100610"]["status"] == "done"
    assert (cfg.out_root / "fMRI" / "100610" / "et_bold_aligned.csv").is_file()


def test_failed_subject_is_retried_and_done_is_skipped(make_cfg, s3_client, stub_steps):
    cfg = make_cfg(s3_client)
    stub_steps.et_trs = 1
    _run(cfg)
    stub_steps.et_trs = 3
    counts, manifest = _run(cfg)
    assert counts["done"] == 1 and manifest["100610"]["status"] == "done"
    counts, _ = _run(cfg)
    assert counts["skipped"] == 1


def test_folder_mode_only_warns_on_longer_bold(make_cfg, stub_steps, caplog):
    """The 2025 folder release concatenates movie runs, so BOLD is longer than the ET run."""
    stub_steps.et_trs, stub_steps.bold_trs = 3, 12
    cfg = make_cfg(source="folder", glasser=None, yeo=None)
    d = cfg.tmp_root / "100610"
    d.mkdir()
    (d / "100610_7T_MOV1_eyetrack.asc").write_text("x")
    (d / "100610_7T_MOV1_eyetrack_summary.csv").write_text("x")
    (d / "tfMRI_MOVIE_7T_Atlas_MSMAll_hp2000_clean_rclean_tclean.dtseries.nii").write_text("x")
    with caplog.at_level(logging.WARNING):
        entry = pipeline.process_subject("100610", cfg)
    assert entry["bold_trs"] == 12 and entry["release"] == pipeline.RELEASE_FOLDER
    assert any("BOLD has 12 TRs but ET has 3" in r.getMessage() for r in caplog.records)


def test_check_tr_counts():
    pipeline.check_tr_counts(921, 921)
    try:
        pipeline.check_tr_counts(1, 921)
    except pipeline.AlignmentError as e:
        assert str(e) == "BOLD has 921 TRs but ET has 1"
    else:
        raise AssertionError("expected AlignmentError")


def test_manifest_save_retries_on_permission_error(tmp_path, monkeypatch):
    from pathlib import Path
    target = tmp_path / "m.json"
    real = Path.replace
    calls = {"n": 0}

    def flaky(self, dest):
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError("locked")
        return real(self, dest)

    monkeypatch.setattr(Path, "replace", flaky)
    pipeline.save_manifest(target, {"a": 1}, wait=0)
    assert calls["n"] == 3 and json.loads(target.read_text()) == {"a": 1}
